# -*- coding: utf-8 -*-

"""Distributed Lanczos for the sharded multiset TTN local problems.

The TDVP-PS sweep solves one local problem per node visit:
:math:`\\exp(-i H_{\\rm loc} \\tau) v`, with :math:`v` the node tensor flattened
over a temporary component batch. The current library stores components as
independent TTNS objects and packs their current node tensors only for the local
solve. Sharding that batch makes the vector distributed -- rank *r* contributes
its owned components -- so the natural solver is a Lanczos whose basis vectors
stay sharded and whose only communication is scalar reductions per iteration.

This is the same algorithm as ``renormalizer.lib.krylov.expm_krylov``; what
changes is that

* ``norm`` and ``vdot`` become ``Allreduce(SUM)``, and
* the two early-exit tests become collective, because a rank that returned
  early while its peers kept iterating would deadlock on the next reduction.

The tridiagonal eigenproblem is solved redundantly on every rank from the same
``alpha``/``beta``, which are bit-identical because they come out of the same
reductions.  So every rank builds the same coefficient vector and no gather is
needed to finish.

Installed as a patch over ``renormalizer.tn.multiset_time_evolution.expm_krylov``
rather than called directly: that keeps the library's sweep -- including its
canonicalisation, environment updates and profiling -- running unmodified.  The
patch is what turns a local-row solve into a global one, and it is also where
ghost rows are refreshed, because "the local tensor just changed" and "the
Krylov solve just returned" are the same moment.
"""

import os
from dataclasses import dataclass, field

import numpy as np
from mpi4py import MPI

from renormalizer.lib.krylov import krylov as krylov_mod
from renormalizer.mps.backend import USE_GPU, xp

import mpi_common

COMM = mpi_common.COMM
RANK = mpi_common.RANK
SIZE = mpi_common.SIZE


@dataclass
class _Stats:
    calls: int = 0
    iterations: int = 0
    max_iterations: int = 0
    beta_returns: int = 0
    converged_returns: int = 0
    full_space_returns: int = 0
    reallocations: int = 0
    max_local_len: int = 0
    max_basis_rows: int = 0
    halo_exchanges: int = 0
    halo_bytes: float = 0.0
    reduction_calls: int = 0
    history: list = field(default_factory=list)


STATS = _Stats()

BLOCK_SIZE = int(os.environ.get("RENO_MS_KRYLOV_BLOCK", "48"))

# How many extra basis vectors to add when a solve outgrows ``block_size``.
# Growth is segmented: a new chunk is appended without reallocating or copying
# the old basis.  This avoids the transient double-basis allocation that killed
# the former chi=104 production run when its Krylov depth first exceeded 112.
GROWTH_STEP = int(os.environ.get("RENO_MS_KRYLOV_GROWTH", "8"))


# --------------------------------------------------------------------------- #
# collectives
# --------------------------------------------------------------------------- #
def _to_host(array):
    if USE_GPU:
        return xp.asnumpy(array)
    return np.asarray(array)


def _from_host_like(array, like):
    """Move a host buffer only when ``like`` is actually device-backed."""
    if USE_GPU and not isinstance(like, np.ndarray):
        return xp.asarray(array)
    return array


def _allreduce_scalar(value, op=MPI.SUM):
    if SIZE == 1:
        return float(value)
    STATS.reduction_calls += 1
    return float(COMM.allreduce(float(value), op=op))


def distributed_norm(local):
    return float(np.sqrt(_allreduce_scalar(float(xp.vdot(local, local).real))))


def distributed_vdot_real(left, right):
    return _allreduce_scalar(float(xp.vdot(left, right).real))


def _all_true(flag):
    if SIZE == 1:
        return bool(flag)
    STATS.reduction_calls += 1
    return bool(COMM.allreduce(1 if flag else 0, op=MPI.MIN))


def _any_true(flag):
    if SIZE == 1:
        return bool(flag)
    STATS.reduction_calls += 1
    return bool(COMM.allreduce(1 if flag else 0, op=MPI.MAX))


# --------------------------------------------------------------------------- #
# halo exchange over the multiset axis
# --------------------------------------------------------------------------- #
class Halo:
    """Refresh ghost rows of a ``(n_resident, dim)`` view from their owners.

    Non-blocking point-to-point rather than an ``Alltoallv``: the plan is a
    handful of whole rows per rank (three of twenty-six for P3HT on four ranks),
    so the collective's bookkeeping would cost more than the messages.

    The buffers go through the host unconditionally.  The OpenMPI build this
    cluster provides is not CUDA-aware, and handing it a device pointer is the
    failure mode that looks like a hang rather than an error.
    """

    def __init__(self, plan: mpi_common.HaloPlan):
        self.plan = plan

    def exchange(self, view):
        """``view`` is a ``(n_resident, dim)`` array; ghost rows are overwritten.

        The global row number is the tag on both ends, so a rank fetching two
        rows from the same owner cannot transpose them.  Receives are posted
        before any send, which is what lets a rank that both sends and receives
        avoid deadlocking on an unbuffered eager limit.
        """
        plan = self.plan
        if plan.trivial or (not plan.send and not plan.recv):
            return view

        dim = view.shape[1]
        dtype = np.dtype(view.dtype)
        requests = []
        recv_buffers = []
        for peer, slot, row in plan.recv:
            buffer = np.empty(dim, dtype=dtype)
            recv_buffers.append((slot, buffer))
            requests.append(
                COMM.Irecv([buffer, mpi_common.mpi_dtype(buffer)], source=peer, tag=row)
            )
        send_buffers = []
        for peer, slot, row in plan.send:
            buffer = np.ascontiguousarray(_to_host(view[slot]))
            send_buffers.append(buffer)  # keep alive until Waitall
            requests.append(
                COMM.Isend([buffer, mpi_common.mpi_dtype(buffer)], dest=peer, tag=row)
            )
        MPI.Request.Waitall(requests)

        # ``USE_GPU`` describes the process backend, not necessarily this
        # particular view.  The TDVP path passes CuPy views, while diagnostics
        # such as ``check_row_consistency`` deliberately operate on host-side
        # NumPy tensor copies even in a GPU process.  Assigning a CuPy array to
        # such a NumPy view asks CuPy for an implicit host conversion and raises
        # a TypeError.  Select the destination backend from the actual view.
        for slot, buffer in recv_buffers:
            view[slot] = _from_host_like(buffer, view)
            STATS.halo_bytes += buffer.nbytes
        STATS.halo_exchanges += 1
        return view


# --------------------------------------------------------------------------- #
# the solver
# --------------------------------------------------------------------------- #
@dataclass
class KrylovLayout:
    """Everything the patched ``expm_krylov`` needs to shard a local problem.

    Set once at setup; the sweep visits nodes of many shapes but the row layout
    is the same for all of them, and ``dim`` is recovered from the vector length.
    """

    n_resident: int
    n_owned: int
    halo: Halo
    distributed: bool
    reduce_partial: bool = False


_LAYOUT: KrylovLayout = None


def set_layout(layout: KrylovLayout):
    global _LAYOUT
    _LAYOUT = layout


def _expm_krylov_coeff(alpha, beta, nrmv, dt):
    try:
        w_hess, u_hess = krylov_mod.eigh_tridiagonal(alpha, beta)
    except np.linalg.LinAlgError:
        h = np.diag(alpha) + np.diag(beta, k=-1) + np.diag(beta, k=1)
        w_hess, u_hess = np.linalg.eigh(h)
    return u_hess @ (nrmv * np.exp(dt * w_hess) * u_hess[0])


def _basis_row(chunks, index):
    """Return one row from a segmented Krylov basis."""
    for chunk in chunks:
        if index < len(chunk):
            return chunk[index]
        index -= len(chunk)
    raise IndexError("Krylov basis row outside allocated chunks")


def _set_basis_row(chunks, index, value):
    for chunk in chunks:
        if index < len(chunk):
            chunk[index] = value
            return
        index -= len(chunk)
    raise IndexError("Krylov basis row outside allocated chunks")


def _combine(alpha, beta, basis_chunks, nrmv, dt):
    coeff = xp.asarray(_expm_krylov_coeff(alpha, beta, nrmv, dt))
    result = xp.zeros(basis_chunks[0].shape[1], dtype=basis_chunks[0].dtype)
    offset = 0
    for chunk in basis_chunks:
        take = min(len(chunk), len(coeff) - offset)
        if take <= 0:
            break
        result += chunk[:take].T @ coeff[offset : offset + take]
        offset += take
    return result


def expm_krylov_distributed(Afunc, dt, vstart, block_size=None):
    """``exp(dt * A) vstart`` with the Lanczos basis sharded over rows.

    ``vstart`` arrives as the *resident* vector the library sweep hands over,
    i.e. ``n_resident * dim`` elements with the ghost rows already correct.  The
    solve runs on the owned rows only; ghost rows are refreshed inside every
    matrix action, and once more before returning, so the caller gets back a
    resident vector that is valid in all rows.
    """
    layout = _LAYOUT
    if layout is None:
        raise RuntimeError("mpi_krylov.set_layout() must run before the first solve")
    block_size = BLOCK_SIZE if block_size is None else int(block_size)

    def check_allocation(nbytes):
        if not USE_GPU:
            return
        reserve = float(os.getenv('GPU_RESERVE_GIB', '4')) * 1024**3
        free, _total = xp.cuda.runtime.memGetInfo()
        pool = xp.get_default_memory_pool()
        reusable = pool.total_bytes() - pool.used_bytes()
        insufficient = nbytes + reserve > free + reusable
        if (_any_true(insufficient) if layout.distributed else insufficient):
            raise MemoryError('COLLECTIVE_GPU_BUDGET: Krylov allocation would consume reserved device headroom')

    if not np.iscomplex(dt):
        dt = dt.real

    vstart = xp.asarray(vstart)
    n_res, n_own = layout.n_resident, layout.n_owned
    if len(vstart) % n_res != 0:
        raise RuntimeError(
            f"Krylov vector length {len(vstart)} is not a multiple of "
            f"{n_res} resident rows"
        )
    dim = len(vstart) // n_res
    resident = vstart.reshape(n_res, dim)

    def matvec_owned(v_owned):
        """Owned rows in, owned rows out, with the halo refreshed in between."""
        work = xp.zeros((n_res, dim), dtype=resident.dtype)
        work[:n_own] = v_owned.reshape(n_own, dim)
        layout.halo.exchange(work)
        out = Afunc(work.reshape(-1)).reshape(n_res, dim)
        if layout.reduce_partial:
            out = _allreduce_array(out)
        return out[:n_own].reshape(-1)

    def matvec_replicated(v_full):
        out = Afunc(v_full).reshape(n_res, dim)
        if layout.reduce_partial:
            out = _allreduce_array(out)
        return out.reshape(-1)

    if layout.distributed:
        v_local = resident[:n_own].reshape(-1).copy()
        matvec = matvec_owned
        norm = distributed_norm
        vdot = distributed_vdot_real
        agree = _all_true
        any_agree = _any_true
    else:
        # Rows are replicated: every rank runs the identical serial Lanczos, so
        # the reductions must *not* be collective (they would double-count) --
        # only the Hamiltonian action is distributed, and it closes with its own
        # Allreduce inside ``matvec_replicated``.
        v_local = resident.reshape(-1).copy()
        matvec = matvec_replicated
        norm = lambda v: float(xp.linalg.norm(v))  # noqa: E731
        vdot = lambda a, b: float(xp.vdot(a, b).real)  # noqa: E731
        agree = bool
        any_agree = bool

    global_len = int(COMM.allreduce(n_own * dim, op=MPI.SUM)) if layout.distributed else n_res * dim
    nrmv = norm(v_local)
    if nrmv == 0:
        # ``nrmv`` is the *global* norm in the sharded branch, so zero here means
        # the local problem is zero on every rank -- exp(A) 0 = 0, with no risk of
        # one rank returning early while another keeps reducing.
        return xp.zeros_like(resident).reshape(-1), 0
    v_local = v_local / nrmv

    alpha = np.zeros(block_size)
    beta = np.zeros(block_size - 1)
    check_allocation(block_size * len(v_local) * v_local.dtype.itemsize)
    basis_chunks = [xp.empty((block_size, len(v_local)), dtype=v_local.dtype)]
    basis_capacity = block_size
    STATS.max_basis_rows = max(STATS.max_basis_rows, basis_capacity)
    _set_basis_row(basis_chunks, 0, v_local)
    res_local = None

    STATS.calls += 1
    STATS.max_local_len = max(STATS.max_local_len, int(len(v_local)))

    def finish(local_result, steps):
        STATS.iterations += steps
        STATS.max_iterations = max(STATS.max_iterations, steps)
        out = xp.zeros((n_res, dim), dtype=resident.dtype)
        if layout.distributed:
            out[:n_own] = local_result.reshape(n_own, dim)
            layout.halo.exchange(out)
        else:
            out[:] = local_result.reshape(n_res, dim)
        return out.reshape(-1), steps

    for j in range(global_len):
        vj = _basis_row(basis_chunks, j)
        w = matvec(vj)
        alpha[j] = vdot(w, vj)

        if j == global_len - 1:
            STATS.full_space_returns += 1
            return finish(_combine(alpha[: j + 1], beta[:j], basis_chunks, nrmv, dt), j + 1)

        if basis_capacity == j + 1:
            grow_by = min(GROWTH_STEP, global_len - basis_capacity)
            check_allocation(grow_by * len(v_local) * v_local.dtype.itemsize)
            basis_chunks.append(
                xp.empty((grow_by, len(v_local)), dtype=v_local.dtype)
            )
            basis_capacity += grow_by
            STATS.max_basis_rows = max(STATS.max_basis_rows, basis_capacity)
            alpha = np.concatenate([alpha, np.zeros(grow_by)])
            beta = np.concatenate([beta, np.zeros(grow_by)])
            STATS.reallocations += 1

        w -= alpha[j] * vj + (beta[j - 1] * _basis_row(basis_chunks, j - 1) if j > 0 else 0)
        beta[j] = norm(w)

        if any_agree(beta[j] < 100 * global_len * np.finfo(float).eps):
            STATS.beta_returns += 1
            return finish(_combine(alpha[: j + 1], beta[:j], basis_chunks, nrmv, dt), j + 1)

        if 3 < j and j % 2 == 0:
            new_res = _combine(alpha[: j + 1], beta[:j], basis_chunks, nrmv, dt)
            local_converged = res_local is not None and bool(
                xp.allclose(new_res, res_local, rtol=1e-8, atol=1e-10)
            )
            if agree(local_converged):
                STATS.converged_returns += 1
                return finish(new_res, j + 1)
            res_local = new_res

        _set_basis_row(basis_chunks, j + 1, w / beta[j])

    raise RuntimeError("distributed Lanczos exhausted the Krylov space without returning")


def _allreduce_array(array):
    """Sum a full ``(n_resident, dim)`` partial result across ranks.

    Only shard stage 2 uses this: the rows are replicated there, so each rank
    computes the contribution of the Hamiltonian blocks it owns and the result
    has to be completed before the next Lanczos step.  It moves a whole vector
    per matrix action, which is why stage 3 exists.
    """
    if SIZE == 1:
        return array
    host = np.ascontiguousarray(_to_host(array))
    COMM.Allreduce(MPI.IN_PLACE, [host, mpi_common.mpi_dtype(host)], op=MPI.SUM)
    return xp.asarray(host) if USE_GPU else host


# --------------------------------------------------------------------------- #
# patch
# --------------------------------------------------------------------------- #
def install_patch():
    """Point the multiset TDVP sweep at the distributed solver."""
    from renormalizer.tn import multiset_time_evolution as mte

    def expm_krylov(Afunc, dt, vstart, block_size=None):
        return expm_krylov_distributed(Afunc, dt, vstart, block_size=block_size)

    mte.expm_krylov = expm_krylov
    return expm_krylov


def summarize(logger, label=None):
    values = np.array(
        [
            STATS.calls,
            STATS.iterations,
            STATS.max_iterations,
            STATS.beta_returns,
            STATS.converged_returns,
            STATS.full_space_returns,
            STATS.reallocations,
            STATS.max_local_len,
            STATS.halo_exchanges,
            STATS.halo_bytes / 1024.0**3,
            STATS.reduction_calls,
        ],
        dtype=np.float64,
    )
    gathered = np.empty((SIZE, values.size), dtype=np.float64) if RANK == 0 else None
    COMM.Gather(values, gathered, root=0)
    if RANK == 0:
        prefix = "krylov usage" if label is None else f"krylov usage {label}"
        calls = gathered[:, 0]
        mean_iterations = np.divide(
            gathered[:, 1], calls, out=np.zeros_like(calls), where=calls > 0
        )
        logger.info(
            "%s: calls/rank=%s mean_iter/rank=%s max_iter=%d "
            "growth_chunks_max=%d",
            prefix,
            gathered[:, 0].astype(int).tolist(),
            np.round(mean_iterations, 3).tolist(),
            int(gathered[:, 2].max()),
            int(gathered[:, 6].max()),
        )
        logger.info(
            "%s by rank [calls, iters, max_iter, beta_ret, conv_ret, "
            "full_ret, realloc, max_local_len, halo_exchanges, halo_GiB, "
            "reductions]: %s",
            prefix,
            np.round(gathered, 3).tolist(),
        )
        if STATS.reallocations and gathered[:, 6].max() > 0:
            logger.warning(
                "the Krylov basis appended %d growth chunk(s); raise "
                "RENO_MS_KRYLOV_BLOCK (currently %d) to avoid segmented growth",
                int(gathered[:, 6].max()),
                BLOCK_SIZE,
            )
