# -*- coding: utf-8 -*-

"""The sharded multiset TTN: one rank, a slice of the electronic rows.

The whole design rests on one observation about ``renormalizer.tn``: every
electronic component is an independent ``TTNS`` and the sweep only packs the
current node across components.  Every operation the TDVP-PS sweep performs is
independent across that temporary component axis -- except the Hamiltonian
action.

    decompose_to_parent / decompose_to_child   independent QR, one per component
    merge_to_parent / merge_to_child           independent component contractions
    population / bond entropies                per-set tree contractions
    hop (ms_hop_expr1 / ms_hop_expr0)          couples sets alpha <-> beta

The current library stores each component as an independent ``TTNS``. Two ranks
holding the same component and applying the same sequence of local operations
therefore produce the same tensor. Expansion can temporarily give components
different shapes, so this adapter applies the library's common padding rule and
then verifies the full bond-dimension profile before a distributed solve.

That turns the parallelisation into something much smaller than a rewrite:

1.  Give each rank a contiguous block of electronic rows plus a read-only ghost
    halo -- the rows its Hamiltonian blocks ``(alpha, beta)`` read but do not
    evolve.  ``mpi_common.RowLayout`` owns that convention.
2.  Build a *local* ``MsTTNO`` from the restricted ``(n_resident x n_resident)``
    model matrix holding only the blocks whose ``alpha`` this rank owns.
    ``MsTTNO.__init__`` discovers its pair list by scanning that matrix, so a
    restricted matrix yields exactly the restricted pair list, and
    ``MsTTNEnviron`` / ``ms_hop_expr1`` / ``ms_hop_expr0`` then hold and scatter
    only local pairs with no changes at all.
3.  Patch ``expm_krylov`` (see ``mpi_krylov_patch``) so the local problems are
    solved by a Lanczos whose basis is sharded over owned rows, refreshing the
    ghost rows inside each matrix action.

After that ``evolve_ms_tdvp_ps`` runs **verbatim**, including its canonicalisation,
its environment updates and its profiling.  What is left for this module is the
setup, the observables that are not per-row, and the bookkeeping that keeps ghost
rows honest.

Shard stages, selected with ``RENO_MS_SHARD_STAGE``:

    1  rows replicated, all pairs on every rank.  Bit-for-bit the serial library,
       with MPI present but idle.  The baseline every consistency check is
       measured against.
    2  rows replicated, pairs sharded by alpha.  Each rank applies the blocks it
       owns and the hop closes with an Allreduce; the Lanczos stays serial and
       redundant.  Cuts the environment and MPO memory by the number of ranks
       while leaving the state replicated -- a correctness stepping stone, and
       the only stage that is useful when the state itself fits comfortably.
    3  rows sharded with a ghost halo, pairs sharded.  Local hop, distributed
       Lanczos, ghost synchronisation. This is the production path.

Zero temperature only.  There is no ancilla axis anywhere in this module.
"""

import ctypes
import gc
import os
import time
from typing import List, Sequence

import numpy as np
from mpi4py import MPI

from renormalizer.mps.backend import USE_GPU, xp
from renormalizer.mps.matrix import asnumpy, asxp_oe_args
from renormalizer.mps.oe_contract_wrap import oe_contract
from renormalizer.tn import MsTTNO, MsTTNS, TTNS
from renormalizer.tn.multiset_time_evolution import evolve_ms_tdvp_ps
from renormalizer.utils.log import package_logger as logger

import mpi_common
import mpi_krylov_patch as mpi_krylov

COMM = mpi_common.COMM
RANK = mpi_common.RANK
SIZE = mpi_common.SIZE

STAGE = int(os.environ.get("RENO_MS_SHARD_STAGE", "3"))
EXPANSION_MODE = os.environ.get("RENO_MS_EXPANSION_MODE", "one_hop").strip().lower()
GRAPH_ROUNDS = int(os.environ.get("RENO_MS_GRAPH_ROUNDS", "0"))
GRAPH_HINT_MAXDIM = int(os.environ.get("RENO_MS_GRAPH_HINT_MAXDIM", "8"))
EXPANSION_SEED = os.environ.get("RENO_MS_EXPANSION_SEED")
PURGE_SETUP_MEMORY = os.environ.get(
    "RENO_MS_PURGE_SETUP_MEMORY", "1"
).strip().lower() not in {
    "0", "false", "no", "off", "",
}
TRIM_HOST_AFTER_STEP = os.environ.get("RENO_MS_TRIM_HOST_AFTER_STEP", "0").strip().lower() not in {
    "0", "false", "no", "off", "",
}

try:
    _MALLOC_TRIM = ctypes.CDLL(None).malloc_trim
    _MALLOC_TRIM.argtypes = [ctypes.c_size_t]
    _MALLOC_TRIM.restype = ctypes.c_int
except (AttributeError, OSError):
    _MALLOC_TRIM = None


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def active_pairs_from_models(ms_models, nset) -> List[tuple]:
    """The global ``(alpha, beta)`` list, without building a single TTNO.

    ``MsTTNO.__init__`` derives its pair list from exactly this scan, in exactly
    this order, so the ids this returns are the ids a *global* MsTTNO would use
    -- which is what the row layout and every log line refer to.  Doing the scan
    separately is what lets a rank decide which rows it needs before paying for
    any operator construction.
    """
    pairs = []
    for alpha in range(nset):
        for beta in range(nset):
            if len(MsTTNO._terms_from_entry(ms_models[alpha][beta])) > 0:
                pairs.append((alpha, beta))
    return pairs


def restrict_models(ms_models, layout: mpi_common.RowLayout, pair_shard=True):
    """The ``(n_resident x n_resident)`` model matrix this rank builds its MsTTNO from.

    Rows are re-indexed into resident-local order; a block survives only if its
    ``alpha`` is one this rank owns (unless ``pair_shard`` is off, in which case
    every block between two resident rows survives -- stage 1).
    """
    n_res = layout.n_resident
    local = [[None] * n_res for _ in range(n_res)]
    kept = []
    for row_a, global_a in enumerate(layout.resident):
        if pair_shard and not layout.owns(global_a):
            continue
        for row_b, global_b in enumerate(layout.resident):
            entry = ms_models[global_a][global_b]
            if len(MsTTNO._terms_from_entry(entry)) == 0:
                continue
            local[row_a][row_b] = entry
            kept.append((global_a, global_b))
    return local, kept


def _flat_rows(tensor, n_rows):
    """``(n_rows, -1)`` view of a node tensor, plus the shape to restore.

    ``merge_to_parent`` leaves the parent tensor as a ``moveaxis`` result, which
    is not contiguous, so a reshape there would silently return a copy and any
    in-place write would be lost.  Forcing contiguity and handing the caller the
    array back makes the write land either way.
    """
    module = xp if (USE_GPU and not isinstance(tensor, np.ndarray)) else np
    flat = module.ascontiguousarray(tensor).reshape(n_rows, -1)
    return flat, tuple(tensor.shape)


def _to_host_ttns(ttns: TTNS) -> TTNS:
    """Copy with every tensor on the host, so it can be pickled through MPI."""
    out = ttns.metacopy()
    for dst, src in zip(out.node_list, ttns.node_list):
        dst.tensor = asnumpy(src.tensor).copy()
        dst.qn = src.qn.copy()
    return out


def _full_graph_rounds(nset: int, pairs, initial_row: int) -> int:
    """Number of Hamiltonian applications needed to reach every row.

    Diagonal blocks do not advance the electronic frontier.  The remaining
    directed ``(alpha, beta)`` blocks mean that amplitude in ``beta`` can seed
    ``alpha``.  P3HT:PCBM needs thirteen rounds: LE1 reaches both neighbouring
    chains immediately and CS13 is the most distant row.
    """
    distance = {int(initial_row): 0}
    frontier = {int(initial_row)}
    while frontier:
        following = set()
        for alpha, beta in pairs:
            if alpha != beta and beta in frontier and alpha not in distance:
                distance[alpha] = distance[beta] + 1
                following.add(alpha)
        frontier = following
    if len(distance) != int(nset):
        missing = sorted(set(range(int(nset))) - set(distance))
        raise RuntimeError(
            "electronic coupling graph is disconnected from initial row "
            f"{initial_row}; unreachable rows: {missing}"
        )
    return max(distance.values())


# --------------------------------------------------------------------------- #
# the sharded state
# --------------------------------------------------------------------------- #
class ShardedMsTTN:
    """A multiset TTNS split over the electronic axis, plus its local operator.

    Attributes worth knowing:

    ``ms_ttns``
        the *local* ``MsTTNS``, with ``nset == layout.n_resident``.  Rows
        ``[0, n_owned)`` are owned; the rest are ghosts, kept equal to their
        owner's copy at all times.
    ``ms_ttno``
        the local ``MsTTNO`` over the restricted model matrix.
    ``pair_map``
        local pair id -> global ``(alpha, beta)``, for logging and for the memory
        report.
    """

    def __init__(
        self,
        basis_tree,
        ms_models,
        nset: int,
        compress_config,
        evolve_config,
        initial_site: int = 0,
        stage: int = None,
        comm=None,
    ):
        self.basis = basis_tree
        self.nset = int(nset)
        self.stage = STAGE if stage is None else int(stage)
        self.comm = COMM if comm is None else comm
        self.compress_config = compress_config
        self.evolve_config = evolve_config
        self.initial_site = int(initial_site)
        self.global_pairs = active_pairs_from_models(ms_models, self.nset)
        replicate = self.stage < 3
        pair_shard = self.stage >= 2
        self.layout = mpi_common.RowLayout(
            self.nset, self.global_pairs, replicate=replicate
        )
        self.halo = mpi_krylov.Halo(mpi_common.HaloPlan(self.layout, comm=self.comm))

        t0 = time.perf_counter()
        local_models, self.pair_map = restrict_models(
            ms_models, self.layout, pair_shard=pair_shard
        )
        self.ms_ttno = MsTTNO(basis_tree, local_models, nset=self.layout.n_resident)
        self.ttno_seconds = time.perf_counter() - t0

        from p3ht_treeX import build_initial_components

        components = build_initial_components(
            basis_tree,
            self.layout.resident,
            self.initial_site,
            compress_config,
            evolve_config,
        )
        # These components are freshly constructed and already owned by this
        # shard.  Current MsTTNS stores independent TTNS objects, so avoid an
        # immediate second deep copy of the complete resident state.
        self.ms_ttns = MsTTNS._from_owned_components(components)
        self.ms_ttns.compress_config = compress_config
        self.ms_ttns.evolve_config = evolve_config
        self._complex_state_ready = False

        mpi_krylov.set_layout(
            mpi_krylov.KrylovLayout(
                n_resident=self.layout.n_resident,
                n_owned=self.layout.n_owned if self.stage >= 3 else self.layout.n_resident,
                halo=self.halo,
                distributed=self.stage >= 3,
                reduce_partial=(self.stage == 2),
            )
        )

        if RANK == 0:
            logger.info(
                "shard stage %d: %d electronic rows, %d active Hamiltonian pairs",
                self.stage,
                self.nset,
                len(self.global_pairs),
            )
        logger.info(
            "rank %d/%d %s, local pairs=%d",
            RANK,
            SIZE,
            self.layout,
            len(self.ms_ttno.active_pairs_index),
        )

    # -- ownership queries -------------------------------------------------- #
    @property
    def n_owned(self):
        return self.layout.n_owned if self.stage >= 3 else self.nset

    @property
    def n_resident(self):
        return self.layout.n_resident

    def owned_global_rows(self) -> List[int]:
        return list(self.layout.owned) if self.stage >= 3 else list(range(self.nset))

    # -- ghost synchronisation --------------------------------------------- #
    def sync_ghost_state(self):
        """Overwrite every ghost row of every node from its owner.

        Needed exactly twice: after the bond-dimension expansion, whose per-row
        result cannot be reproduced locally for a row this rank does not own, and
        as the repair step if ``check_row_consistency`` ever finds drift.  It is
        *not* needed inside the sweep -- the Krylov patch refreshes ghosts at
        every node visit, and everything between visits is per-row.
        """
        if self.halo.plan.trivial:
            return 0.0
        t0 = time.perf_counter()
        for inode in range(len(self.ms_ttns.node_list)):
            batch = self.ms_ttns.node_tensor_batch(inode)
            flat, shape = _flat_rows(batch, self.n_resident)
            self.halo.exchange(flat)
            self.ms_ttns.set_node_tensor_batch(inode, flat.reshape(shape))
        self.ms_ttns._population_cache = None
        return time.perf_counter() - t0

    def check_row_consistency(self, atol=1e-10):
        """Largest disagreement between a ghost row and its owner's copy.

        A diagnostic, not part of the algorithm: it re-fetches the ghosts into a
        scratch buffer and compares.  Zero-communication canonicalisation is the
        one assumption in this design that is cheap to state and expensive to
        debug if it is ever wrong, so it is worth being able to measure.
        """
        if self.halo.plan.trivial:
            return 0.0
        worst = 0.0
        for inode in range(len(self.ms_ttns.node_list)):
            batch = self.ms_ttns.node_tensor_batch(inode)
            flat, _ = _flat_rows(batch, self.n_resident)
            probe = flat.copy()
            self.halo.exchange(probe)
            for _, slot, _row in self.halo.plan.recv:
                diff = float(abs(asnumpy(probe[slot] - flat[slot])).max())
                worst = max(worst, diff)
        worst = mpi_common.gather_max(worst)
        if worst > atol and RANK == 0:
            logger.warning(
                "ghost rows drifted from their owners by %.3e (> %.1e); "
                "local canonicalisation is not reproducing the owner bit for bit",
                worst,
                atol,
            )
        return worst

    # -- setup: bond dimension expansion ----------------------------------- #
    def expand_bond_dimension(
        self,
        coef: float = 1e-10,
        use_hint: bool = True,
        mode: str = None,
        graph_rounds: int = None,
        graph_hint_maxdim: int = None,
    ):
        """Sharded ``MsTTNS.expand_bond_dimension_multiset``.

        ``one_hop`` follows multiset-MPS at the electronic-block level: add the
        directly coupled states and then apply the diagonal Hamiltonian.

        ``full_graph`` first constructs the global Krylov frontier
        ``H|psi>, H^2|psi>, ...`` until every electronic row is reached.  Each
        rank advances its owned rows concurrently and exchanges only the small
        compressed frontier with neighbouring ranks.  The accumulated hint for
        each row is then used by the same diagonal expansion.  This restores
        the initializer used by the successful P3HT production trajectory and
        prevents distant LE/CS rows from retaining only random padding.

        Shapes are asserted to agree across ranks afterwards.  They do agree --
        the expansion targets ``min(chi, dims below, dims above)``, which is a
        property of the tree -- but a silent mismatch here would only surface
        much later as a wrong contraction, so it is worth one Allreduce.
        """
        mode = EXPANSION_MODE if mode is None else str(mode).strip().lower()
        aliases = {
            "one_hop": "one_hop",
            "mps": "one_hop",
            "mps_compatible": "one_hop",
            "full_graph": "full_graph",
            "global": "full_graph",
            "global_krylov": "full_graph",
        }
        if mode not in aliases:
            raise ValueError(
                f"unknown expansion mode {mode!r}; expected one of {sorted(aliases)}"
            )
        mode = aliases[mode]
        graph_rounds = GRAPH_ROUNDS if graph_rounds is None else int(graph_rounds)
        graph_hint_maxdim = (
            GRAPH_HINT_MAXDIM
            if graph_hint_maxdim is None
            else int(graph_hint_maxdim)
        )
        if graph_hint_maxdim < 1:
            raise ValueError("graph_hint_maxdim must be positive")

        # Keep references to the initial components rather than deep-copying
        # the complete resident state.  _expand_component_bond_dimension makes
        # its own copy of the one component it is about to modify, while the
        # graph-hint builder and TTNO.apply are read-only.  At chi=128 the old
        # deep copy retained tens of GiB across all ranks for the whole setup.
        old_state = self.ms_ttns
        originals = old_state.to_ttns_list(copy=False)
        self.compress_config.set_bonddim(len(originals[0].bond_dims))
        for ttns in originals:
            ttns.compress_config = self.compress_config.copy()
            ttns.evolve_config = self.evolve_config.copy()

        graph_hints = None
        if use_hint and mode == "full_graph":
            graph_hints = self._build_full_graph_hints(
                originals,
                rounds=graph_rounds,
                hint_maxdim=graph_hint_maxdim,
            )

        # From here on the component references in ``originals`` are the only
        # part of the old state that is needed.  Dropping the MsTTNS wrapper
        # also drops its extra root reference and lets processed component
        # trees be collected one row at a time below.
        self.ms_ttns = None
        del old_state

        if graph_hints is not None:
            # A full-graph hint already contains the required off-diagonal
            # information.  Ghost originals are therefore no longer read by
            # _expand_row; release them before the high-rank diagonal Krylov
            # expansion starts.
            for local_beta in range(self.n_owned, len(originals)):
                originals[local_beta] = None
        self._release_setup_memory("after global hints")

        expanded_local = {}
        for local_alpha in range(self.n_owned):
            global_alpha = self.layout.resident[local_alpha]
            graph_hint = (
                graph_hints[local_alpha] if graph_hints is not None else None
            )
            # TTNS.random uses NumPy.  A single process-global stream assigns a
            # different random complement to the same electronic row when the
            # MPI row partition changes (for example four versus eight ranks),
            # despite identical startup seeds.  Seed by global electronic row
            # for the complete physical expansion, then restore the caller's
            # stream.  This makes setup reproducible across rank counts without
            # coupling independent rows to their local processing order.
            random_state = None
            if EXPANSION_SEED is not None:
                random_state = np.random.get_state()
                np.random.seed(
                    (int(EXPANSION_SEED) + 104729 * int(global_alpha))
                    % (2 ** 32)
                )
            try:
                expanded_local[local_alpha] = self._expand_row(
                    local_alpha,
                    originals,
                    coef,
                    use_hint,
                    graph_hint=graph_hint,
                )
            finally:
                if random_state is not None:
                    np.random.set_state(random_state)

            if graph_hints is not None:
                # In full-graph mode neither object is needed by a later row.
                # TTNS nodes have parent/child cycles, hence explicit GC below.
                graph_hints[local_alpha] = None
                originals[local_alpha] = None

            self._release_setup_memory(
                "after expanded row %d" % global_alpha
            )
            logger.info(
                "rank %d expanded electronic row %d (%d/%d)",
                RANK,
                global_alpha,
                local_alpha + 1,
                self.n_owned,
            )

        # one_hop can read neighbouring originals while expanding any row, so
        # those references are released only after the complete local loop.
        originals.clear()
        if graph_hints is not None:
            graph_hints.clear()
        self._release_setup_memory("before expanded-row exchange")

        components = self._gather_expanded_rows(expanded_local)
        expanded_local.clear()

        # Entries are freshly expanded owned rows or complete TTNS objects
        # received from their owner.  Transfer ownership without another full
        # resident-state copy.
        new = MsTTNS._from_owned_components(components)
        new.compress_config = self.compress_config.copy()
        new.evolve_config = self.evolve_config.copy()
        self.ms_ttns = new
        self._complex_state_ready = False
        self._release_setup_memory("after expanded-row exchange")
        self._assert_bond_dims_agree()

        if RANK == 0:
            logger.info(
                "sharded expansion complete: %d local rows; bond dims max %d, mean %.2f",
                self.n_owned,
                max(self.ms_ttns.bond_dims),
                float(np.mean(self.ms_ttns.bond_dims)),
            )
        return self

    @staticmethod
    def _release_setup_memory(phase):
        """Release one-off expansion temporaries without slowing TDVP sweeps.

        CuPy caches freed device blocks.  That is desirable during repeated
        time-evolution sweeps, but harmful between independent electronic-row
        expansions: the next row may require a differently sized SVD block and
        fail although several GiB are only cached.  Setup has just a few rows
        per rank, so return unused device/pinned blocks and trim free host heap
        pages here.  Live TTNS tensors are never affected by these pool calls.
        """
        gc.collect()
        if not PURGE_SETUP_MEMORY:
            return

        gpu_message = ""
        if USE_GPU:
            pool = xp.get_default_memory_pool()
            pinned_pool = xp.get_default_pinned_memory_pool()
            used_before = int(pool.used_bytes())
            reserved_before = int(pool.total_bytes())
            pool.free_all_blocks()
            pinned_pool.free_all_blocks()
            used_after = int(pool.used_bytes())
            reserved_after = int(pool.total_bytes())
            free_bytes, total_bytes = xp.cuda.runtime.memGetInfo()
            gib = float(1024 ** 3)
            gpu_message = (
                "; GPU pool used %.2f->%.2f GiB, reserved %.2f->%.2f GiB, "
                "device free %.2f/%.2f GiB"
                % (
                    used_before / gib,
                    used_after / gib,
                    reserved_before / gib,
                    reserved_after / gib,
                    int(free_bytes) / gib,
                    int(total_bytes) / gib,
                )
            )

        if _MALLOC_TRIM is not None:
            _MALLOC_TRIM(0)
        logger.info("rank %d setup cleanup %s%s", RANK, phase, gpu_message)

    def _compress_graph_hint(self, hint, hint_maxdim):
        if hint is None or hint.norm == 0:
            return None
        hint.compress_config = self.compress_config.copy()
        hint.evolve_config = self.evolve_config.copy()
        hint = hint.normalize("ttns_and_coeff")
        hint = hint.canonicalise().compress(int(hint_maxdim))
        return hint.normalize("ttns_and_coeff")

    def _exchange_frontier(self, owned_frontier):
        """Return resident-row frontier, fetching ghost rows from owners."""
        resident = [None] * self.n_resident
        for local_alpha, hint in owned_frontier.items():
            resident[local_alpha] = hint
        if self.halo.plan.trivial:
            return resident

        requests = []
        for peer, slot, row in self.halo.plan.send:
            hint = resident[slot]
            payload = None if hint is None else _to_host_ttns(hint)
            requests.append(self.comm.isend(payload, dest=peer, tag=row))
        for peer, slot, row in self.halo.plan.recv:
            resident[slot] = self.comm.recv(source=peer, tag=row)
        MPI.Request.Waitall(requests)
        for hint in resident:
            if hint is not None:
                hint.compress_config = self.compress_config.copy()
                hint.evolve_config = self.evolve_config.copy()
        return resident

    def _build_full_graph_hints(self, originals, rounds=0, hint_maxdim=8):
        """Build compressed ``H^n|psi>`` hints over the full electronic graph."""
        required_rounds = _full_graph_rounds(
            self.nset, self.global_pairs, self.initial_site
        )
        if rounds <= 0:
            rounds = required_rounds
        if rounds < required_rounds:
            raise ValueError(
                f"full-graph expansion needs at least {required_rounds} rounds "
                f"from row {self.initial_site}, got {rounds}"
            )

        initial_owned = {}
        for local_alpha in range(self.n_owned):
            if self.layout.resident[local_alpha] == self.initial_site:
                initial_owned[local_alpha] = self._compress_graph_hint(
                    originals[local_alpha].copy(), hint_maxdim
                )
            else:
                initial_owned[local_alpha] = None
        frontier = self._exchange_frontier(initial_owned)
        accumulated = [None] * self.n_owned

        for iround in range(1, rounds + 1):
            next_owned = {}
            for local_alpha in range(self.n_owned):
                terms = []
                for pair_id in self.ms_ttno.active_pairs_by_alpha[local_alpha]:
                    pair_alpha, local_beta = self.ms_ttno.active_pairs_index[pair_id]
                    assert pair_alpha == local_alpha
                    if frontier[local_beta] is None:
                        continue
                    pair_ttno = self.ms_ttno.active_pair_ttnos[pair_id]
                    terms.append(pair_ttno.apply(frontier[local_beta]))
                next_hint = MsTTNS._sum_ttns(
                    terms, compress=True, temp_m_trunc=hint_maxdim
                )
                next_hint = self._compress_graph_hint(next_hint, hint_maxdim)
                next_owned[local_alpha] = next_hint

                if next_hint is None:
                    continue
                combined = (
                    next_hint.copy()
                    if accumulated[local_alpha] is None
                    else MsTTNS._sum_ttns(
                        [accumulated[local_alpha], next_hint],
                        compress=True,
                        temp_m_trunc=hint_maxdim,
                    )
                )
                accumulated[local_alpha] = self._compress_graph_hint(
                    combined, hint_maxdim
                )

            frontier = self._exchange_frontier(next_owned)
            active_local = sum(
                next_owned[i] is not None for i in range(self.n_owned)
            )
            active_global = int(self.comm.allreduce(active_local, op=MPI.SUM))
            if RANK == 0:
                logger.info(
                    "multiset TTN global Krylov enrichment round %d/%d: "
                    "%d active rows",
                    iround,
                    rounds,
                    active_global,
                )

        missing_local = [
            self.layout.resident[i]
            for i, hint in enumerate(accumulated)
            if hint is None
        ]
        missing = self.comm.allgather(missing_local)
        missing = sorted(row for rows in missing for row in rows)
        if missing:
            raise RuntimeError(
                f"full-graph Krylov expansion did not seed rows {missing}"
            )
        return accumulated

    def _expand_row(
        self, local_alpha, originals, coef, use_hint, graph_hint=None
    ):
        ttns_alpha = originals[local_alpha]
        if not use_hint:
            expanded = MsTTNS._expand_component_bond_dimension(
                ttns_alpha, hint_ttno=None, coef=coef, ex_ttns=None
            )
        else:
            diag_ttno = None
            cross_states = []
            for pair_id in self.ms_ttno.active_pairs_by_alpha[local_alpha]:
                pair_alpha, local_beta = self.ms_ttno.active_pairs_index[pair_id]
                assert pair_alpha == local_alpha
                pair_ttno = self.ms_ttno.active_pair_ttnos[pair_id]
                if local_beta == local_alpha:
                    diag_ttno = pair_ttno
                elif graph_hint is None:
                    cross_states.append(pair_ttno.apply(originals[local_beta]))
            ex_ttns = graph_hint
            if ex_ttns is None and cross_states:
                ex_ttns = MsTTNS._sum_ttns(cross_states, compress=False)
            if ex_ttns is not None:
                ex_ttns.compress_config = self.compress_config.copy()
                ex_ttns.evolve_config = self.evolve_config.copy()
            expanded = MsTTNS._expand_component_bond_dimension(
                ttns_alpha, hint_ttno=diag_ttno, coef=coef, ex_ttns=ex_ttns
            )
        expanded.scale(float(abs(expanded.coeff)), inplace=True)
        expanded.coeff = 1.0
        # Fixed-rank compression is an upper bound and a sparse physical hint
        # can return fewer columns.  The current component-list MsTTNS packs a
        # node on demand, which requires every resident component to have the
        # same layout.  Apply the same final padding rule as the latest library
        # expand_bond_dimension_multiset implementation.
        target_dims = np.minimum(
            np.asarray(self.compress_config.max_dims),
            expanded.bond_dims_exact,
        ).astype(int)
        if not np.array_equal(np.asarray(expanded.bond_dims, dtype=int), target_dims):
            expanded = MsTTNS._pad_component_bond_dimension(
                expanded, target_dims, coef=coef
            )
        expanded.compress_config = self.compress_config.copy()
        expanded.evolve_config = self.evolve_config.copy()
        return expanded

    def _gather_expanded_rows(self, expanded_local):
        """Assemble the resident component list, fetching ghosts from owners.

        One point-to-point round per ghost row, pickled: the expansion happens
        once per run, so the cost of shipping whole TTNS objects here is
        irrelevant next to the clarity of not having to serialise them by hand.
        """
        components = [None] * self.n_resident
        for local_alpha, ttns in expanded_local.items():
            components[local_alpha] = ttns
        if self.halo.plan.trivial:
            return components

        requests = []
        for peer, slot, row in self.halo.plan.send:
            payload = _to_host_ttns(components[slot])
            requests.append(self.comm.isend(payload, dest=peer, tag=row))
        for peer, slot, row in self.halo.plan.recv:
            components[slot] = self.comm.recv(source=peer, tag=row)
        MPI.Request.Waitall(requests)

        missing = [i for i, c in enumerate(components) if c is None]
        if missing:
            raise RuntimeError(f"rank {RANK}: resident rows {missing} were never filled")
        for component in components:
            component.compress_config = self.compress_config.copy()
            component.evolve_config = self.evolve_config.copy()
        return components

    def _assert_bond_dims_agree(self):
        component_dims = np.asarray(self.ms_ttns.component_bond_dims, dtype=np.int64)
        if not np.all(component_dims == component_dims[0]):
            bad_components = np.where(np.any(component_dims != component_dims[0], axis=1))[0]
            raise RuntimeError(
                f"rank {RANK}: resident components {bad_components.tolist()} "
                "do not share one TTNS tensor layout"
            )
        dims = component_dims[0]
        if SIZE == 1:
            return
        lo = np.empty_like(dims)
        hi = np.empty_like(dims)
        self.comm.Allreduce([dims, MPI.INT64_T], [lo, MPI.INT64_T], op=MPI.MIN)
        self.comm.Allreduce([dims, MPI.INT64_T], [hi, MPI.INT64_T], op=MPI.MAX)
        if not np.array_equal(lo, hi):
            bad = np.where(lo != hi)[0]
            raise RuntimeError(
                f"bond dimensions disagree across ranks at nodes {bad.tolist()}: "
                f"min {lo[bad].tolist()} vs max {hi[bad].tolist()}"
            )

    # -- evolution ---------------------------------------------------------- #
    def ensure_complex_state(self):
        """Convert the resident state once, in place, before real-time TDVP.

        The old path called ``to_complex()`` without ``inplace=True`` at every
        step.  That deep-copied every component tree and left the old
        bidirectionally-linked tree for cyclic GC.  The tensor layout and
        dtype do not change during TDVP, so one in-place conversion is both
        sufficient and substantially smaller in host-memory high water.
        """
        if self._complex_state_ready:
            return self
        components = self.ms_ttns.to_ttns_list(copy=False)
        all_complex = all(
            np.iscomplexobj(node.tensor)
            for component in components
            for node in component.node_list
        )
        if not all_complex:
            self.ms_ttns.to_complex(inplace=True)
        if not all(
            np.iscomplexobj(node.tensor)
            for component in components
            for node in component.node_list
        ):
            raise RuntimeError("in-place MsTTNS complex conversion was incomplete")
        self._complex_state_ready = True
        return self

    @staticmethod
    def _release_step_memory():
        """Collect cycles; optionally purge reusable allocator pages.

        Purging is disabled in production.  It is useful for a leak probe, but
        returning tens of GiB of pinned/host pages to the OS after every sweep
        makes the next sweep allocate and pin them again and roughly doubles
        the measured chi=128 step time.
        """
        gc.collect()
        if TRIM_HOST_AFTER_STEP:
            if USE_GPU:
                try:
                    xp.get_default_pinned_memory_pool().free_all_blocks()
                except AttributeError:
                    pass
            if _MALLOC_TRIM is not None:
                _MALLOC_TRIM(0)

    def evolve(self, tau: float, normalize: bool = True):
        """One real-time TDVP-PS step of the sharded state.

        The library's sweep is called unchanged; the only distributed pieces are
        the patched Krylov solver underneath it and the normalisation on top.
        """
        self.ensure_complex_state()
        self.ms_ttns.compress_config = self.compress_config.copy()
        self.ms_ttns.evolve_config = self.evolve_config.copy()
        try:
            evolved = evolve_ms_tdvp_ps(self.ms_ttns, self.ms_ttno, -1j, tau)
            if evolved is not self.ms_ttns:
                raise RuntimeError("sharded TDVP unexpectedly replaced the MsTTNS state")
            self.ms_ttns._population_cache = None
            if normalize:
                self.normalize()
        finally:
            self._release_step_memory()
        return self

    def normalize(self):
        """Divide by the *global* norm, i.e. the sum over all electronic rows.

        The library's ``ms_normalize`` would divide by the norm of the rows this
        rank happens to hold.  Reducing over owned rows -- never resident ones,
        which would count a ghost twice -- gives the same scalar on every rank,
        so ghost rows stay equal to their owners' copies without an exchange.
        """
        resident = self._resident_population()
        norm2 = float(np.sum(resident[: self.n_owned]).real)
        if SIZE > 1 and self.stage >= 3:
            norm2 = float(self.comm.allreduce(norm2, op=MPI.SUM))
        if norm2 <= 0:
            raise RuntimeError(f"non-positive state norm^2 = {norm2!r}")
        scale = np.sqrt(norm2)
        # In the current component-list representation MsTTNS.root belongs to
        # component 0 only.  Every resident component (including ghosts) must
        # receive the same global scale so owner and ghost remain identical.
        for component in self.ms_ttns.to_ttns_list(copy=False):
            component.root.tensor = component.root.tensor / scale
        self.ms_ttns._population_cache = np.asarray(resident) / norm2
        return self

    def _resident_population(self):
        return np.asarray(self.ms_ttns.population())

    # -- observables -------------------------------------------------------- #
    def population(self) -> np.ndarray:
        """The global ``nset``-vector of electronic populations.

        ``MsTTNS.population`` is a per-row tree contraction, so each rank's owned
        rows are already the final values; only the assembly is collective.
        """
        resident = self._resident_population()
        if self.stage < 3 or SIZE == 1:
            return np.asarray(resident[: self.nset], dtype=float).real
        owned = np.ascontiguousarray(resident[: self.n_owned].real, dtype=np.float64)
        out = np.empty(self.nset, dtype=np.float64)
        self.comm.Allgatherv(
            owned,
            [out, self.layout.owner_counts, self.layout.owner_displs, MPI.DOUBLE],
        )
        return out

    @property
    def bond_dims(self) -> List[int]:
        return list(self.ms_ttns.bond_dims)

    def bond_entropy_summary(self, populations=None, atol: float = 1e-14):
        """Per-row bond entropies, restricted to owned rows and then reduced.

        Returns ``(S_maxbond_normed, S_maxbond_unnormed)`` as the global maxima
        over rows and bonds -- the two scalars the single-GPU treeX runs record.
        The per-row curves are not assembled: they would need an Allgatherv of an
        ``nset x n_nodes`` array every step, and nothing downstream reads them.

        Only owned rows are walked.  Each row costs a full tree of singular
        values, so computing the ghosts too would waste roughly a third of the
        work on numbers another rank is already producing.
        """
        if populations is None:
            populations = self._resident_population()
        # calc_bond_singular_values() makes its own canonicalisation copy.  Do
        # not duplicate the entire resident state, including ghosts, here too.
        components = self.ms_ttns.to_ttns_list(copy=False)[: self.n_owned]
        s_normed = 0.0
        s_unnormed = 0.0
        for local_alpha, component in enumerate(components):
            population = max(float(np.real(populations[local_alpha])), 0.0)
            if population <= 0.0 or not component.root.children:
                continue
            best = 0.0
            for inode, sigma in enumerate(component.calc_bond_singular_values()):
                if self.ms_ttns.node_list[inode].parent is None:
                    continue
                weights = np.square(np.abs(np.asarray(sigma, dtype=float)))
                q = weights / population
                q = q[q > atol]
                if q.size == 0:
                    continue
                entropy = -float(np.sum(q * np.log(q)))
                best = max(best, 0.0 if abs(entropy) < atol else entropy)
            s_normed = max(s_normed, best)
            s_unnormed = max(
                s_unnormed, population * best - population * float(np.log(population))
            )
        if SIZE > 1:
            s_normed = mpi_common.gather_max(s_normed)
            s_unnormed = mpi_common.gather_max(s_unnormed)
        return float(s_normed), float(s_unnormed)

    def rdm_el(self, chunk: int = None) -> np.ndarray:
        """The full ``nset x nset`` electronic reduced density matrix.

        This is the one observable that does not shard: element ``(i, j)`` is the
        overlap of rows *i* and *j*, so every pair of rows has to meet somewhere.
        Each rank computes its own ``n_owned x nset`` row block and the blocks are
        summed into place, which keeps the arithmetic at one full matrix rather
        than the ``SIZE``-fold duplication a broadcast-everything scheme would
        cause.

        The rows it does not hold arrive in chunks, so the transient footprint is
        one chunk of components rather than a second copy of the whole state.  It
        is still by far the most expensive observable here -- hence ``IF_RDM`` and
        ``RDM_INTERVAL`` in the driver, whose default is final-only.
        """
        chunk = int(os.environ.get("RDM_CHUNK", "2")) if chunk is None else int(chunk)
        chunk = max(chunk, 1)
        rdm = np.zeros((self.nset, self.nset), dtype=complex)
        owned_rows = self.owned_global_rows()

        if self.stage < 3 or SIZE == 1:
            block = np.asarray(self.ms_ttns.rdm_el())
            return block[: self.nset, : self.nset]

        # MsTTNS.node_list is the topology/tensors of component 0 only now.
        # Pack the owned components explicitly at each node.
        owned_local = list(range(self.n_owned))
        bra_nodes = [
            asnumpy(self.ms_ttns.node_tensor_batch(inode, owned_local))
            for inode in range(len(self.ms_ttns.node_list))
        ]
        host_components = None

        for peer in range(SIZE):
            first = int(self.layout.owner_displs[peer])
            count = int(self.layout.owner_counts[peer])
            peer_rows = list(range(first, first + count))
            for start in range(0, count, chunk):
                rows = peer_rows[start : start + chunk]
                if RANK == peer:
                    if host_components is None:
                        host_components = [
                            _to_host_ttns(c)
                            for c in self.ms_ttns.to_ttns_list(copy=False)[: self.n_owned]
                        ]
                    payload = [host_components[row - first] for row in rows]
                else:
                    payload = None
                payload = self.comm.bcast(payload, root=peer)
                ket_nodes = [
                    np.stack([c.node_list[inode].tensor for c in payload])
                    for inode in range(len(self.ms_ttns.node_list))
                ]
                block = self._cross_overlaps(bra_nodes, ket_nodes)
                # ``block[li, lj]`` is <psi_i|psi_j> with *i* the bra.  The
                # library's ``rdm_el`` returns the transpose of that -- element
                # (i, j) there is <psi_j|psi_i> -- so the block is deposited
                # transposed, or every off-diagonal comes out conjugated.
                for li, i in enumerate(owned_rows):
                    for lj, j in enumerate(rows):
                        rdm[j, i] = block[li, lj]
        del host_components

        buffer = np.ascontiguousarray(rdm)
        self.comm.Allreduce(
            MPI.IN_PLACE, [buffer, mpi_common.mpi_dtype(buffer)], op=MPI.SUM
        )
        return buffer

    def _cross_overlaps(self, bra_nodes, ket_nodes) -> np.ndarray:
        """``<psi_i|psi_j>`` for every bra row *i* and ket row *j*.

        The same postorder tree contraction ``MsTTNS.rdm_el`` performs, with the
        bra and the ket taken from two *different* row stacks so the batch is
        ``n_bra x n_ket`` instead of ``nset x nset``.  Reusing the library method
        on a temporary state would force the bra and ket sets to be equal, which
        for a sharded run means contracting a batch several times larger than the
        block actually wanted.

        Index handling is delegated to the state's own ``_norm_node_indices`` so
        the leg naming cannot drift from the library's.
        """
        state = self.ms_ttns
        bra_idx = ("shard_bra", str(id(self)))
        ket_idx = ("shard_ket", str(id(self)))
        env_children = {node: [] for node in state.node_list}
        root_env = None
        for node in state.postorder_list():
            inode = state.node_idx[node]
            args = []
            for ichild, child_env in enumerate(env_children[node]):
                child = node.children[ichild]
                args.extend(
                    [
                        child_env,
                        [
                            bra_idx,
                            ket_idx,
                            state._norm_parent_indices(child, conj=True),
                            state._norm_parent_indices(child, conj=False),
                        ],
                    ]
                )
            args.extend(
                [bra_nodes[inode].conj(), [bra_idx] + state._norm_node_indices(node, conj=True)]
            )
            args.extend([ket_nodes[inode], [ket_idx] + state._norm_node_indices(node, conj=False)])
            args.append(
                [
                    bra_idx,
                    ket_idx,
                    state._norm_parent_indices(node, conj=True),
                    state._norm_parent_indices(node, conj=False),
                ]
            )
            env = asnumpy(oe_contract(*asxp_oe_args(args)))
            if node.parent is None:
                root_env = env
            else:
                env_children[node.parent].append(env)
        n_bra, n_ket = bra_nodes[0].shape[0], ket_nodes[0].shape[0]
        return root_env.reshape(n_bra, n_ket, -1).sum(axis=2)

    # -- reporting ---------------------------------------------------------- #
    def describe(self) -> dict:
        return {
            "stage": self.stage,
            "nset": self.nset,
            "n_owned": self.n_owned,
            "n_resident": self.n_resident,
            "owned_rows": self.owned_global_rows(),
            "ghost_rows": list(self.layout.ghost),
            "n_global_pairs": len(self.global_pairs),
            "n_local_pairs": len(self.ms_ttno.active_pairs_index),
            "ttno_bond_dims_max": int(
                max(max(t.bond_dims) for t in self.ms_ttno.active_pair_ttnos)
            ),
            "state_bond_dims_max": int(max(self.ms_ttns.bond_dims)),
            "ttno_seconds": self.ttno_seconds,
        }
