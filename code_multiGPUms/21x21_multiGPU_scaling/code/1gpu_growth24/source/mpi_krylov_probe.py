# -*- coding: utf-8 -*-

"""Low-overhead CUDA-event probe for the production MPI Krylov solver.

The numerical path is the stage-4 distributed implementation in
``multiset_4gpu/code/mpi_krylov_patch.py``.  CUDA events are resolved only at
scalar conversions that the algorithm already performs.  No synchronization,
MPI barrier, logging, or file I/O is added to the Krylov iteration loop.
"""

import copy
import time

import numpy as np
from mpi4py import MPI

from renormalizer.mps.backend import xp

import mpi_apply_hop_patch as mpi_hop
import mpi_krylov_patch as mpi_base
from krylov_probe import KrylovProbe, _EventPair


class MpiKrylovProbe(KrylovProbe):
    """Instrument the distributed Lanczos solver on one MPI rank."""

    def __init__(self, output_path, metadata=None):
        super().__init__(output_path, metadata=metadata)
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()
        # The production MPI solver makes a local copy after partitioning.
        self._events["input_copy"] = _EventPair()

    def _host_call(self, label, callable_, *args, **kwargs):
        started = time.perf_counter_ns()
        try:
            return callable_(*args, **kwargs)
        finally:
            self.add_host(label, (time.perf_counter_ns() - started) * 1.0e-9)

    def _sum(self, value, label):
        return self._host_call(label, self.comm.allreduce, value, op=MPI.SUM)

    def _all_true(self, value):
        reduced = self._host_call(
            "mpi_convergence_allreduce",
            self.comm.allreduce,
            1 if value else 0,
            op=MPI.MIN,
        )
        return bool(reduced)

    def _reconstruct_local(self, alpha, beta, basis, norm, dt, event):
        started = time.perf_counter_ns()
        coeff = mpi_base._expm_krylov_coeff(alpha, beta, norm, dt)
        self.add_host(
            "projected_eigh_and_coefficients",
            (time.perf_counter_ns() - started) * 1.0e-9,
        )
        event.begin()
        result = basis[: len(coeff)].T @ xp.asarray(coeff)
        event.finish()
        return result

    def _finish_result(self, local_result, vstart_is_local, counts, displs):
        if vstart_is_local:
            return local_result
        return self._host_call(
            "mpi_result_allgather",
            mpi_base._gather_result_xp,
            local_result,
            counts,
            displs,
        )

    def expm_krylov(self, Afunc, dt, vstart, block_size=50):
        """Numerically equivalent instrumented MPI distributed Krylov path."""
        solver_started = time.perf_counter_ns()
        if not np.iscomplex(dt):
            dt = dt.real

        vector_block_count = getattr(Afunc, "_reno_vector_block_count", None)
        local_rows = getattr(Afunc, "_reno_local_rows", None)
        if self.size <= 1 or local_rows is None:
            raise RuntimeError(
                "MPI Krylov probe requires the multi-rank stage-4 local-row path"
            )
        if vector_block_count is None:
            raise RuntimeError("MPI Krylov probe requires vector-block metadata")

        input_event = self._events["input_asarray"]
        input_event.begin()
        vstart = xp.asarray(vstart)
        input_event.finish()

        local_rows = int(local_rows)
        if local_rows <= 0 or len(vstart) % local_rows != 0:
            raise ValueError(
                "Local Krylov vector length is not divisible by local_rows: "
                "length=%d local_rows=%d" % (len(vstart), local_rows)
            )
        vector_dim = len(vstart) // local_rows
        global_len = int(vector_block_count) * vector_dim
        electron_counts, electron_displs = mpi_base._partition_counts(
            int(vector_block_count)
        )
        if int(electron_counts[self.rank]) != local_rows:
            raise RuntimeError(
                "Krylov alpha partition disagrees with sharded MPS layout"
            )
        counts = electron_counts * vector_dim
        displs = electron_displs * vector_dim
        local_count = int(counts[self.rank])

        copy_event = self._events["input_copy"]
        copy_event.begin()
        vstart_local = vstart.copy()
        copy_event.finish()
        del vstart

        norm_event = self._events["initial_norm"]
        norm_event.begin()
        local_sq_gpu = xp.vdot(vstart_local, vstart_local).real
        norm_event.finish()
        wait_started = time.perf_counter_ns()
        local_sq = float(local_sq_gpu)  # Existing device-to-host synchronization.
        self.add_host(
            "initial_norm_scalar_wait",
            (time.perf_counter_ns() - wait_started) * 1.0e-9,
        )
        # The existing norm conversion has completed the previous solver's
        # deferred final reconstruction, so reading that event adds no sync.
        self._resolve_deferred_final(synchronize=False)
        self._record_event("input_asarray", input_event)
        self._record_event("input_asarray", copy_event)
        self._record_event("initial_vector_norm", norm_event)
        nrmv = float(np.sqrt(self._sum(local_sq, "mpi_initial_norm_allreduce")))
        assert nrmv > 0

        scale_event = self._events["initial_scale"]
        scale_event.begin()
        vstart_local = vstart_local / nrmv
        scale_event.finish()

        alpha = np.zeros(block_size)
        beta = np.zeros(block_size - 1)
        allocation_started = time.perf_counter_ns()
        basis = xp.empty((block_size, local_count), dtype=vstart_local.dtype)
        self.add_host(
            "basis_initial_allocation",
            (time.perf_counter_ns() - allocation_started) * 1.0e-9,
        )
        basis_event = self._events["initial_basis"]
        basis_event.begin()
        basis[0] = vstart_local
        basis_event.finish()
        pending = [
            ("initial_vector_scale", scale_event, self.current_step),
            ("initial_basis_write", basis_event, self.current_step),
        ]
        res_local = None

        self.solver_calls += 1
        mpi_base._CTX.calls += 1
        mpi_base._CTX.distributed_calls += 1
        mpi_base._CTX.local_slice_calls += 1
        mpi_base._CTX.max_global_len = max(
            mpi_base._CTX.max_global_len, int(global_len)
        )
        mpi_base._CTX.max_local_len = max(
            mpi_base._CTX.max_local_len, int(local_count)
        )
        mpi_base._CTX.max_basis_rows = max(
            mpi_base._CTX.max_basis_rows, int(len(basis))
        )
        mpi_hop.set_distributed_layout(
            counts,
            mode="local",
            electron_counts=electron_counts,
            electron_displs=electron_displs,
            vector_dim=vector_dim,
        )

        def finish(iterations, reason, local_result, deferred_event=None):
            result = self._finish_result(
                local_result, True, counts, displs
            )
            self.lanczos_iterations += int(iterations)
            self.termination_reasons[reason] = (
                self.termination_reasons.get(reason, 0) + 1
            )
            self.add_host(
                "krylov_solver_inclusive",
                (time.perf_counter_ns() - solver_started) * 1.0e-9,
            )
            if deferred_event is not None:
                if self._deferred_final is not None:
                    raise RuntimeError(
                        "unresolved final Krylov event would be overwritten"
                    )
                self._deferred_final = (deferred_event, self.current_step)
            return result, int(iterations)

        try:
            for j in range(global_len):
                h_event = self._events["hamiltonian"]
                h_started = time.perf_counter_ns()
                h_event.begin()
                w_local = Afunc(basis[j])
                h_event.finish()
                self.add_host(
                    "hamiltonian_action_inclusive",
                    (time.perf_counter_ns() - h_started) * 1.0e-9,
                )
                if len(w_local) != local_count:
                    raise RuntimeError(
                        "Distributed Krylov expected local Afunc output length "
                        "%d, got %d on rank %d"
                        % (local_count, len(w_local), self.rank)
                    )

                alpha_event = self._events["alpha"]
                alpha_event.begin()
                alpha_local_gpu = xp.vdot(w_local, basis[j]).real
                alpha_event.finish()
                wait_started = time.perf_counter_ns()
                alpha_local = float(alpha_local_gpu)
                self.add_host(
                    "alpha_scalar_conversion_wait",
                    (time.perf_counter_ns() - wait_started) * 1.0e-9,
                )
                for label, pair, step in pending:
                    self._record_event(label, pair, step=step)
                pending = []
                self._record_event("hamiltonian_action", h_event)
                self._record_event("alpha_projection_vdot", alpha_event)
                alpha[j] = self._sum(alpha_local, "mpi_alpha_allreduce")

                if j == global_len - 1:
                    mpi_base._CTX.full_space_returns += 1
                    final_event = self._events["final_reconstruction"]
                    result_local = self._reconstruct_local(
                        alpha[: j + 1], beta[:j], basis[: j + 1],
                        nrmv, dt, final_event,
                    )
                    return finish(
                        j + 1, "full_vector_space", result_local, final_event
                    )

                growth_event = None
                if len(basis) == j + 1:
                    allocation_started = time.perf_counter_ns()
                    new_basis = xp.empty(
                        (len(basis) + block_size, local_count), dtype=basis.dtype
                    )
                    self.add_host(
                        "basis_growth_allocation",
                        (time.perf_counter_ns() - allocation_started) * 1.0e-9,
                    )
                    old_basis = basis
                    growth_event = self._events["growth_copy"]
                    growth_event.begin()
                    new_basis[: len(old_basis)] = old_basis
                    growth_event.finish()
                    self.basis_growth_calls += 1
                    self.basis_growth_bytes += int(old_basis.nbytes)
                    basis = new_basis
                    del old_basis
                    cpu_started = time.perf_counter_ns()
                    alpha = np.concatenate([alpha, np.zeros(block_size)])
                    beta = np.concatenate([beta, np.zeros(block_size)])
                    self.add_host(
                        "basis_growth_cpu_arrays",
                        (time.perf_counter_ns() - cpu_started) * 1.0e-9,
                    )
                    mpi_base._CTX.max_basis_rows = max(
                        mpi_base._CTX.max_basis_rows, int(len(basis))
                    )

                recurrence_event = self._events["recurrence"]
                recurrence_event.begin()
                w_local -= alpha[j] * basis[j] + (
                    beta[j - 1] * basis[j - 1] if j > 0 else 0
                )
                recurrence_event.finish()

                residual_event = self._events["residual_norm"]
                residual_event.begin()
                beta_local_gpu = xp.vdot(w_local, w_local).real
                residual_event.finish()
                wait_started = time.perf_counter_ns()
                beta_local_sq = float(beta_local_gpu)
                self.add_host(
                    "beta_scalar_conversion_wait",
                    (time.perf_counter_ns() - wait_started) * 1.0e-9,
                )
                if growth_event is not None:
                    self._record_event("basis_growth_copy", growth_event)
                self._record_event("three_term_recurrence", recurrence_event)
                self._record_event("residual_norm", residual_event)
                beta[j] = float(
                    np.sqrt(self._sum(beta_local_sq, "mpi_beta_allreduce"))
                )

                if beta[j] < 100 * global_len * np.finfo(float).eps:
                    mpi_base._CTX.beta_any_returns += 1
                    final_event = self._events["final_reconstruction"]
                    result_local = self._reconstruct_local(
                        alpha[: j + 1], beta[:j], basis[: j + 1],
                        nrmv, dt, final_event,
                    )
                    return finish(
                        j + 1, "beta_breakdown", result_local, final_event
                    )

                if 3 < j and j % 2 == 0:
                    reconstruction_event = self._events["reconstruction"]
                    new_res_local = self._reconstruct_local(
                        alpha[: j + 1], beta[:j], basis[: j + 1],
                        nrmv, dt, reconstruction_event,
                    )
                    local_converged = False
                    if res_local is not None:
                        allclose_event = self._events["allclose"]
                        allclose_event.begin()
                        converged_gpu = xp.allclose(
                            new_res_local, res_local,
                            rtol=1.0e-8, atol=1.0e-10,
                        )
                        allclose_event.finish()
                        local_converged = bool(converged_gpu)
                        self._record_event(
                            "projected_exponential_matmul", reconstruction_event
                        )
                        self._record_event(
                            "convergence_allclose", allclose_event
                        )
                    else:
                        pending.append(
                            (
                                "projected_exponential_matmul",
                                reconstruction_event,
                                self.current_step,
                            )
                        )
                    if self._all_true(local_converged):
                        mpi_base._CTX.converged_all_returns += 1
                        return finish(
                            j + 1, "allclose_converged", new_res_local
                        )
                    res_local = new_res_local

                write_event = self._events["basis_write"]
                write_event.begin()
                basis[j + 1] = w_local / beta[j]
                write_event.finish()
                pending.append(
                    ("basis_normalize_write", write_event, self.current_step)
                )
        finally:
            mpi_hop.set_distributed_layout(None, mode="none")

        raise AssertionError("unreachable Krylov loop termination")

    def snapshot(self):
        result = super().snapshot()
        result["metadata"].update(
            {"rank": self.rank, "world_size": self.size, "mpi_stage": 4}
        )
        result["notes"].extend(
            [
                "The Hamiltonian CUDA-event interval encloses the MPI-aware Afunc; synchronous host-staged communication can appear as an idle gap in that interval.",
                "MPI collective wall timers overlap the inclusive Krylov timer and must not be added to it.",
                "Every rank writes an independent profile; cross-rank aggregation uses the critical rank rather than summing concurrent ranks.",
            ]
        )
        return copy.deepcopy(result)
