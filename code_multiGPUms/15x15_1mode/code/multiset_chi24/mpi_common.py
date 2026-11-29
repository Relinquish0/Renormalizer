# -*- coding: utf-8 -*-

"""Rank/GPU bootstrap and the electronic-row ownership convention.

Import this *before* anything that pulls in ``renormalizer.mps.backend``:
``configure_rank_gpu()`` sets ``RENO_GPU``, which the backend reads at import
time and never re-reads.

The row layout defined here is the single convention every other module in this
directory uses. It is a contiguous split of the independent TTNS components,
so "the rows rank *r* owns" and "the part of a temporary packed component batch
rank *r* contributes" are the same thing by construction.

Terminology, used consistently across this case:

owned rows
    the electronic rows (``alpha``) this rank evolves.  Every row is owned by
    exactly one rank.
ghost rows
    rows this rank must be able to *read* because some active Hamiltonian block
    ``(alpha, beta)`` with ``alpha`` owned has ``beta`` on another rank.  Ghosts
    are read-only replicas, refreshed from their owner.
resident rows
    owned + ghost, in that order.  This is the ``nset`` of the local
    ``MsTTNS``/``MsTTNO`` pair, and the order is fixed so a local row index
    below ``n_owned`` is always an owned row.
"""

import os
import resource

import numpy as np
from mpi4py import MPI

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()


def local_rank():
    for key in (
        "OMPI_COMM_WORLD_LOCAL_RANK",
        "SLURM_LOCALID",
        "MV2_COMM_WORLD_LOCAL_RANK",
    ):
        value = os.environ.get(key)
        if value is not None:
            return int(value)
    return RANK


def configure_rank_gpu():
    """Pin this rank to one GPU by setting ``RENO_GPU`` before the backend loads.

    ``RENO_NO_GPU=1`` skips the pinning, which is how the CPU consistency test
    and the login-node budget tool keep the backend on NumPy without each rank
    first trying to open a device that is not there.
    """
    if os.environ.get("RENO_NO_GPU", "0").strip().lower() not in {"0", "false", "no", ""}:
        os.environ.pop("RENO_GPU", None)
        return None
    lrank = local_rank()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        visible_count = len([item for item in visible.split(",") if item.strip()])
        gpu_id = 0 if visible_count <= 1 else lrank % visible_count
    else:
        gpu_id = lrank
    os.environ["RENO_GPU"] = str(gpu_id)
    return gpu_id


# --------------------------------------------------------------------------- #
# row partition
# --------------------------------------------------------------------------- #
def partition_counts(n, size=None):
    """Return a contiguous row partition for ``size`` ranks.

    By default the remainder is assigned to the lowest ranks, preserving the
    original layout.  ``RENO_MS_ROW_PARTITION=tail`` assigns it to the highest
    ranks instead.  The latter is useful when rank 0 also carries logging and
    coordination work; for 26 rows on 8 ranks it gives exactly
    ``3/3/3/3/3/3/4/4``.
    """
    size = SIZE if size is None else size
    base, rem = divmod(n, size)
    policy = os.environ.get("RENO_MS_ROW_PARTITION", "head").strip().lower()
    if policy == "head":
        extra_ranks = set(range(rem))
    elif policy == "tail":
        extra_ranks = set(range(size - rem, size))
    else:
        raise ValueError(
            "RENO_MS_ROW_PARTITION must be 'head' or 'tail', got %r" % policy
        )
    counts = np.array(
        [base + (1 if r in extra_ranks else 0) for r in range(size)],
        dtype=np.int64,
    )
    displs = np.concatenate(([0], np.cumsum(counts[:-1]))).astype(np.int64)
    return counts, displs


class RowLayout:
    """Which electronic rows this rank owns, ghosts and can therefore read.

    ``active_pairs`` is the global ``MsTTNO.active_pairs_index``; the ghost set
    follows from it, so a model with a different coupling graph automatically
    gets the right halo without touching this class.

    ``replicate=True`` degenerates to "every rank owns every row", which is what
    shard stages 1 and 2 use.
    """

    def __init__(self, nset, active_pairs, size=None, rank=None, replicate=False):
        self.size = SIZE if size is None else size
        self.rank = RANK if rank is None else rank
        self.nset = int(nset)
        self.replicate = bool(replicate)

        if self.replicate:
            self.counts = np.array([self.nset] * self.size, dtype=np.int64)
            self.displs = np.zeros(self.size, dtype=np.int64)
            self.owner_counts, self.owner_displs = partition_counts(self.nset, self.size)
            self.owned = list(range(self.nset))
            self.ghost = []
        else:
            self.counts, self.displs = partition_counts(self.nset, self.size)
            self.owner_counts, self.owner_displs = self.counts, self.displs
            start = int(self.displs[self.rank])
            self.owned = list(range(start, start + int(self.counts[self.rank])))
            owned_set = set(self.owned)
            ghost = set()
            for alpha, beta in active_pairs:
                if int(alpha) in owned_set and int(beta) not in owned_set:
                    ghost.add(int(beta))
            self.ghost = sorted(ghost)

        # resident order: owned first, then ghosts.  Nothing may depend on the
        # ghost order beyond it being identical on both ends of an exchange,
        # which sorting guarantees.
        self.resident = list(self.owned) + list(self.ghost)
        self.local_of = {row: i for i, row in enumerate(self.resident)}

        self.owners = np.empty(self.nset, dtype=np.int64)
        for owner, (count, first) in enumerate(zip(self.owner_counts, self.owner_displs)):
            self.owners[first : first + count] = owner

    # -- queries ----------------------------------------------------------- #
    @property
    def n_owned(self):
        return len(self.owned)

    @property
    def n_ghost(self):
        return len(self.ghost)

    @property
    def n_resident(self):
        return len(self.resident)

    def owns(self, row):
        return self.owner_of(row) == self.rank

    def owner_of(self, row):
        return int(self.owners[row])

    def owned_pair_ids(self, active_pairs):
        """Global pair ids whose ``alpha`` this rank owns.

        In ``replicate`` mode the rows are everywhere but the *pairs* are still
        partitioned by the notional owner, which is exactly what shard stage 2
        wants.  Pass ``pair_shard=False`` to the wrapper instead if every rank
        should carry every pair (stage 1).
        """
        mine = {row for row in range(self.nset) if self.owner_of(row) == self.rank}
        return [pid for pid, (alpha, _) in enumerate(active_pairs) if int(alpha) in mine]

    def local_pairs(self, active_pairs, pair_shard=True):
        """``(global_pair_id, local_alpha, local_beta)`` for the pairs we carry.

        Every ``beta`` involved is resident by construction of the ghost set, so
        the returned local indices always exist.  With ``pair_shard=False`` every
        rank carries every pair, which only makes sense when the rows are
        replicated too (shard stage 1).
        """
        pair_ids = self.owned_pair_ids(active_pairs) if pair_shard else list(range(len(active_pairs)))
        out = []
        for pid in pair_ids:
            alpha, beta = active_pairs[pid]
            out.append((pid, self.local_of[int(alpha)], self.local_of[int(beta)]))
        return out

    def __repr__(self):
        return (
            f"RowLayout(rank={self.rank}/{self.size}, owned={self.n_owned}, "
            f"ghost={self.n_ghost}, resident={self.n_resident}/{self.nset}, "
            f"replicate={self.replicate})"
        )


class HaloPlan:
    """Static send/recv lists for refreshing ghost rows from their owners.

    Built once: the resident sets never change during a run, so neither do the
    exchange lists.  Rows are exchanged whole, which keeps every message
    contiguous in a ``(n_resident, dim)`` view regardless of the node.
    """

    def __init__(self, layout: RowLayout, comm=None):
        self.layout = layout
        self.comm = COMM if comm is None else comm
        self.trivial = layout.replicate or layout.size == 1

        # what we need to receive: (peer, local_slot, global_row)
        self.recv = [
            (layout.owner_of(row), layout.local_of[row], int(row)) for row in layout.ghost
        ]

        # what we must send: every rank publishes the ghosts it wants, so the
        # owners learn what to push without any global model knowledge.
        wanted = self.comm.allgather([int(row) for row in layout.ghost]) if not self.trivial else []
        self.send = []
        for peer, rows in enumerate(wanted):
            if peer == layout.rank:
                continue
            for row in rows:
                if layout.owner_of(row) == layout.rank:
                    self.send.append((peer, layout.local_of[row], int(row)))

        # The global row number is the message tag on both sides.  It is the one
        # label the sender and the receiver agree on without extra negotiation --
        # their local slots for the same row generally differ.
        self.n_recv_rows = len(self.recv)
        self.n_send_rows = len(self.send)

    def __repr__(self):
        return f"HaloPlan(recv={len(self.recv)}, send={len(self.send)}, trivial={self.trivial})"


# --------------------------------------------------------------------------- #
# memory probes
# --------------------------------------------------------------------------- #
def host_peak_gb():
    """Peak resident set size of this rank, in GiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0**2)


def host_rss_gb():
    try:
        with open("/proc/self/statm") as handle:
            pages = int(handle.read().split()[1])
        return pages * resource.getpagesize() / (1024.0**3)
    except Exception:
        return 0.0


def gpu_report():
    """(pool_used, pool_total, device_used, device_total) in GiB, or zeros."""
    if os.environ.get("RENO_NO_GPU", "0") == "1":
        return (0., 0., 0., 0.)
    try:
        import cupy
    except ImportError:
        return (0.0, 0.0, 0.0, 0.0)
    gib = 1024.0**3
    pool = cupy.get_default_memory_pool()
    try:
        free, total = cupy.cuda.runtime.memGetInfo()
        dev_used, dev_total = (total - free) / gib, total / gib
    except Exception:
        dev_used = dev_total = 0.0
    return (pool.used_bytes() / gib, pool.total_bytes() / gib, dev_used, dev_total)


def gather_max(value):
    if SIZE == 1:
        return float(value)
    return float(COMM.allreduce(float(value), op=MPI.MAX))


def gather_all(value):
    if SIZE == 1:
        return [float(value)]
    return [float(item) for item in COMM.allgather(float(value))]


def mpi_dtype(array):
    return MPI._typedict[np.dtype(array.dtype).char]
