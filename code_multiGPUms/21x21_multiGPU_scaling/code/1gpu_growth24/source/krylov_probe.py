# -*- coding: utf-8 -*-

"""Low-overhead, CUDA-event timing for the serial Lanczos/Krylov solver.

The implementation below is intentionally kept numerically equivalent to
``renormalizer.lib.krylov.krylov.expm_krylov``.  CUDA events measure device
execution on CuPy's current stream.  Event durations are read only after a
scalar conversion (alpha/beta/allclose) has already synchronized that stream.
Consequently the hot loop introduces no additional CUDA synchronization.
"""

import copy
import json
import logging
import os
import time

import numpy as np
from scipy.linalg import eigh_tridiagonal

from renormalizer.mps.backend import USE_GPU, xp


logger = logging.getLogger(__name__)


class _EventPair:
    def __init__(self):
        self.start = xp.cuda.Event()
        self.end = xp.cuda.Event()

    def begin(self):
        self.start.record()

    def finish(self):
        self.end.record()

    def seconds(self):
        return float(xp.cuda.get_elapsed_time(self.start, self.end)) * 1.0e-3


class KrylovProbe:
    """Accumulate exact stream time and host wall time without inner-loop I/O."""

    DEVICE_LABELS = (
        "input_asarray",
        "initial_vector_norm",
        "initial_vector_scale",
        "initial_basis_write",
        "hamiltonian_action",
        "alpha_projection_vdot",
        "three_term_recurrence",
        "residual_norm",
        "basis_normalize_write",
        "basis_growth_copy",
        "projected_exponential_matmul",
        "convergence_allclose",
    )

    def __init__(self, output_path, metadata=None):
        if not USE_GPU:
            raise RuntimeError("The Krylov CUDA-event probe requires the CuPy backend")
        self.output_path = os.path.abspath(output_path)
        self.metadata = dict(metadata or {})
        self.device = {}
        self.host = {}
        self.step_device = {}
        self.step_host = {}
        self.steps = []
        self.current_step = 1
        self.status = "created"
        self.error = None
        self.solver_calls = 0
        self.lanczos_iterations = 0
        self.termination_reasons = {}
        self.basis_growth_calls = 0
        self.basis_growth_bytes = 0
        self.final_flush_synchronizations = 0
        self._step_started_ns = None
        self._deferred_final = None
        self._events = {
            name: _EventPair()
            for name in (
                "input_asarray",
                "initial_norm",
                "initial_scale",
                "initial_basis",
                "hamiltonian",
                "alpha",
                "recurrence",
                "residual_norm",
                "basis_write",
                "growth_copy",
                "reconstruction",
                "allclose",
                "final_reconstruction",
            )
        }

    @staticmethod
    def _add_to(stats, label, seconds, calls=1):
        entry = stats.setdefault(
            label,
            {"calls": 0, "seconds": 0.0, "max_seconds": 0.0},
        )
        entry["calls"] += int(calls)
        entry["seconds"] += float(seconds)
        entry["max_seconds"] = max(entry["max_seconds"], float(seconds))

    def _step_stats(self, container, step):
        return container.setdefault(str(int(step)), {})

    def add_device(self, label, seconds, step=None):
        if step is None:
            step = self.current_step
        self._add_to(self.device, label, seconds)
        self._add_to(self._step_stats(self.step_device, step), label, seconds)

    def add_host(self, label, seconds, step=None):
        if step is None:
            step = self.current_step
        self._add_to(self.host, label, seconds)
        self._add_to(self._step_stats(self.step_host, step), label, seconds)

    def _record_event(self, label, pair, step=None):
        self.add_device(label, pair.seconds(), step=step)

    def _resolve_deferred_final(self, synchronize=False):
        if self._deferred_final is None:
            return
        pair, step = self._deferred_final
        if synchronize:
            pair.end.synchronize()
            self.final_flush_synchronizations += 1
        self._record_event("projected_exponential_matmul", pair, step=step)
        self._deferred_final = None

    def start_evolution(self):
        self.status = "running"
        self._step_started_ns = time.perf_counter_ns()

    def finish_step(self, step):
        now = time.perf_counter_ns()
        self.steps.append(
            {
                "step": int(step),
                "wall_seconds": (
                    (now - self._step_started_ns) * 1.0e-9
                    if self._step_started_ns is not None
                    else None
                ),
            }
        )
        self.current_step = int(step) + 1
        self._step_started_ns = now

    def _reconstruct(self, alpha, beta, V, v_norm, dt, pair):
        started = time.perf_counter_ns()
        try:
            w_hess, u_hess = eigh_tridiagonal(alpha, beta)
        except np.linalg.LinAlgError:
            logger.warning(
                "Tridiagonal diagonalization in Krylov solver failed, size:%d. "
                "Usually this means: (1) Unphysical Hamiltonian OR (2) large step size.",
                len(alpha),
            )
            h = np.diag(alpha) + np.diag(beta, k=-1) + np.diag(beta, k=1)
            w_hess, u_hess = np.linalg.eigh(h)
        coeff = u_hess @ (v_norm * np.exp(dt * w_hess) * u_hess[0])
        self.add_host(
            "projected_eigh_and_coefficients",
            (time.perf_counter_ns() - started) * 1.0e-9,
        )
        pair.begin()
        result = V @ xp.asarray(coeff)
        pair.finish()
        return result

    def _finish_solver(self, started_ns, iterations, reason, result, defer_pair=None):
        self.solver_calls += 1
        self.lanczos_iterations += int(iterations)
        self.termination_reasons[reason] = self.termination_reasons.get(reason, 0) + 1
        self.add_host(
            "krylov_solver_inclusive",
            (time.perf_counter_ns() - started_ns) * 1.0e-9,
        )
        if defer_pair is not None:
            if self._deferred_final is not None:
                raise RuntimeError("unresolved final Krylov event would be overwritten")
            self._deferred_final = (defer_pair, self.current_step)
        return result, int(iterations)

    def expm_krylov(self, Afunc, dt, vstart, block_size=50):
        """Instrumented numerical equivalent of the production Krylov routine."""
        solver_started = time.perf_counter_ns()
        if not np.iscomplex(dt):
            dt = dt.real

        input_event = self._events["input_asarray"]
        input_event.begin()
        vstart = xp.asarray(vstart)
        input_event.finish()
        norm_event = self._events["initial_norm"]
        norm_event.begin()
        nrmv_gpu = xp.linalg.norm(vstart)
        norm_event.finish()
        nrmv = float(nrmv_gpu)  # Existing algorithmic synchronization point.
        # The norm conversion also completes the final matmul from the previous
        # solver call, so its event can now be read without an added sync.
        self._resolve_deferred_final(synchronize=False)
        self._record_event("input_asarray", input_event)
        self._record_event("initial_vector_norm", norm_event)
        assert nrmv > 0
        scale_event = self._events["initial_scale"]
        scale_event.begin()
        vstart = vstart / nrmv
        scale_event.finish()

        alpha = np.zeros(block_size)
        beta = np.zeros(block_size - 1)

        allocation_started = time.perf_counter_ns()
        V = xp.empty((block_size, len(vstart)), dtype=vstart.dtype)
        self.add_host(
            "basis_initial_allocation",
            (time.perf_counter_ns() - allocation_started) * 1.0e-9,
        )
        initial_basis_event = self._events["initial_basis"]
        initial_basis_event.begin()
        V[0] = vstart
        initial_basis_event.finish()
        pending = [
            ("initial_vector_scale", scale_event, self.current_step),
            ("initial_basis_write", initial_basis_event, self.current_step),
        ]
        res = None

        for j in range(len(vstart)):
            h_event = self._events["hamiltonian"]
            h_submit_started = time.perf_counter_ns()
            h_event.begin()
            w = Afunc(V[j])
            h_event.finish()
            self.add_host(
                "hamiltonian_action_python_submission",
                (time.perf_counter_ns() - h_submit_started) * 1.0e-9,
            )

            alpha_event = self._events["alpha"]
            alpha_event.begin()
            alpha_gpu = xp.vdot(w, V[j]).real
            alpha_event.finish()
            wait_started = time.perf_counter_ns()
            alpha[j] = alpha_gpu  # Existing algorithmic synchronization point.
            self.add_host(
                "alpha_scalar_conversion_wait",
                (time.perf_counter_ns() - wait_started) * 1.0e-9,
            )
            for label, pair, step in pending:
                self._record_event(label, pair, step=step)
            pending = []
            self._record_event("hamiltonian_action", h_event)
            self._record_event("alpha_projection_vdot", alpha_event)

            if j == len(vstart) - 1:
                final_event = self._events["final_reconstruction"]
                result = self._reconstruct(
                    alpha[: j + 1], beta[:j], V[: j + 1, :].T, nrmv, dt, final_event
                )
                return self._finish_solver(
                    solver_started,
                    j + 1,
                    "full_vector_space",
                    result,
                    defer_pair=final_event,
                )

            growth_event = None
            if len(V) == j + 1:
                grow = min(block_size, 24)  # Match the multi-rank 24-row growth.
                allocation_started = time.perf_counter_ns()
                new_V = xp.empty((len(V) + grow, len(vstart)), dtype=vstart.dtype)
                self.add_host(
                    "basis_growth_allocation",
                    (time.perf_counter_ns() - allocation_started) * 1.0e-9,
                )
                old_V = V
                growth_event = self._events["growth_copy"]
                growth_event.begin()
                new_V[: len(old_V)] = old_V
                growth_event.finish()
                self.basis_growth_calls += 1
                self.basis_growth_bytes += int(old_V.nbytes)
                V = new_V
                del old_V
                cpu_growth_started = time.perf_counter_ns()
                alpha = np.concatenate([alpha, np.zeros(grow)])
                beta = np.concatenate([beta, np.zeros(grow)])
                self.add_host(
                    "basis_growth_cpu_arrays",
                    (time.perf_counter_ns() - cpu_growth_started) * 1.0e-9,
                )

            recurrence_event = self._events["recurrence"]
            recurrence_event.begin()
            w -= alpha[j] * V[j] + (beta[j - 1] * V[j - 1] if j > 0 else 0)
            recurrence_event.finish()

            residual_norm_event = self._events["residual_norm"]
            residual_norm_event.begin()
            beta_gpu = xp.linalg.norm(w)
            residual_norm_event.finish()
            wait_started = time.perf_counter_ns()
            beta[j] = beta_gpu  # Existing algorithmic synchronization point.
            self.add_host(
                "beta_scalar_conversion_wait",
                (time.perf_counter_ns() - wait_started) * 1.0e-9,
            )
            if growth_event is not None:
                self._record_event("basis_growth_copy", growth_event)
            self._record_event("three_term_recurrence", recurrence_event)
            self._record_event("residual_norm", residual_norm_event)

            if beta[j] < 100 * len(vstart) * np.finfo(float).eps:
                final_event = self._events["final_reconstruction"]
                result = self._reconstruct(
                    alpha[: j + 1], beta[:j], V[: j + 1, :].T, nrmv, dt, final_event
                )
                return self._finish_solver(
                    solver_started,
                    j + 1,
                    "beta_breakdown",
                    result,
                    defer_pair=final_event,
                )

            if 3 < j and j % 2 == 0:
                reconstruction_event = self._events["reconstruction"]
                new_res = self._reconstruct(
                    alpha[: j + 1], beta[:j], V[: j + 1].T, nrmv, dt, reconstruction_event
                )
                if res is not None:
                    allclose_event = self._events["allclose"]
                    allclose_event.begin()
                    converged_gpu = xp.allclose(
                        res, new_res, rtol=1.0e-8, atol=1.0e-10
                    )
                    allclose_event.finish()
                    converged = bool(converged_gpu)  # Existing synchronization point.
                    self._record_event(
                        "projected_exponential_matmul", reconstruction_event
                    )
                    self._record_event("convergence_allclose", allclose_event)
                    if converged:
                        return self._finish_solver(
                            solver_started, j + 1, "allclose_converged", new_res
                        )
                else:
                    pending.append(
                        (
                            "projected_exponential_matmul",
                            reconstruction_event,
                            self.current_step,
                        )
                    )
                res = new_res

            basis_event = self._events["basis_write"]
            basis_event.begin()
            V[j + 1] = w / beta[j]
            basis_event.finish()
            pending.append(("basis_normalize_write", basis_event, self.current_step))

        raise AssertionError("unreachable Krylov loop termination")

    def snapshot(self):
        return {
            "metadata": copy.deepcopy(self.metadata),
            "status": self.status,
            "error": copy.deepcopy(self.error),
            "device_seconds": copy.deepcopy(self.device),
            "host_wall_seconds": copy.deepcopy(self.host),
            "per_step_device_seconds": copy.deepcopy(self.step_device),
            "per_step_host_wall_seconds": copy.deepcopy(self.step_host),
            "steps": copy.deepcopy(self.steps),
            "solver": {
                "calls": int(self.solver_calls),
                "lanczos_iterations": int(self.lanczos_iterations),
                "termination_reasons": copy.deepcopy(self.termination_reasons),
                "basis_growth_calls": int(self.basis_growth_calls),
                "basis_growth_bytes": int(self.basis_growth_bytes),
                "final_flush_synchronizations": int(self.final_flush_synchronizations),
            },
            "notes": [
                "CUDA event durations are device execution time on CuPy's current stream.",
                "No CUDA synchronization is added inside the Krylov iteration loop.",
                "Events are read at the solver's existing alpha/beta/allclose scalar synchronization points.",
                "At most one synchronization is issued after evolution to flush the final deferred reconstruction event.",
                "No inner-loop logging or background GPU/host memory sampler is enabled.",
            ],
        }

    def dump(self, status=None, error=None):
        if status is not None:
            self.status = status
        if error is not None:
            self.error = error
        try:
            self._resolve_deferred_final(synchronize=True)
        except BaseException as flush_error:
            if self.error is None:
                self.error = {
                    "type": type(flush_error).__name__,
                    "message": str(flush_error),
                }
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        temporary = self.output_path + ".tmp"
        with open(temporary, "w") as handle:
            json.dump(self.snapshot(), handle, indent=2, sort_keys=True)
        os.replace(temporary, self.output_path)
