"""Explicit ownership boundary for the optional native tensor-network engine."""
import importlib
import os
import threading
import numpy as np

try:
    native = importlib.import_module("renormalizer._core._engine")
    import_error = None
except ImportError as exc:
    native = None
    import_error = str(exc)


def available():
    return native is not None


def require():
    if native is None:
        raise RuntimeError("Build cpp/ with RENO_BUILD_CUDA_ENGINE=ON: " + str(import_error))
    return native


def charges(values):
    array = np.asarray(values)
    if array.dtype.kind != "i":
        raise TypeError("native engine requires signed integer QN labels")
    return array.astype(np.int64, copy=False).tolist()


def configure_reference_arithmetic(context, flags=127):
    """Pinned CUDA arithmetic adapter; no Python calls occur during a sweep."""
    if not hasattr(require(), "configure_reference_runtime") or not hasattr(
        context, "set_reference_flags"
    ):
        raise RuntimeError("Rebuild the native extension with RENO_REFERENCE_ARITHMETIC=ON")
    from pathlib import Path
    import cupy as cp
    from cupy.cuda import cub
    from cupy._core import _accelerator

    if context.device < 0 or str(cp.cuda.Device(context.device).compute_capability) != "70":
        raise NotImplementedError("reference arithmetic is currently validated for V100 (sm70)")
    if cp.__version__ != "12.3.0" or np.__version__ != "1.24.3":
        raise NotImplementedError(
            "reference arithmetic currently validates CuPy 12.3.0 / NumPy 1.24.3"
        )
    if _accelerator.get_routine_accelerators() != [
        1
    ] or _accelerator.get_reduction_accelerators() != [1]:
        raise NotImplementedError("reference arithmetic requires the default CUB accelerators")
    libraries = list((Path(np.__file__).parent.parent / "numpy.libs").glob("libopenblas64_*.so"))
    if len(libraries) != 1:
        raise NotImplementedError("reference arithmetic requires the NumPy ILP64 OpenBLAS wheel")
    require().configure_reference_runtime(
        cub.__file__, str(libraries[0]), np.core._multiarray_umath.__file__
    )
    context.set_reference_flags(flags)


def _import_owned_array(value, context):
    array = np.asarray(value, dtype=np.complex128)
    if (
        getattr(context, "reference_flags", 0) & 64
        and array.flags.f_contiguous
        and not array.flags.c_contiguous
    ):
        axes = tuple(reversed(range(array.ndim)))
        return require().Tensor.from_numpy(array.transpose(axes), context).transpose(axes)
    return require().Tensor.from_numpy(array, context)


class NativeMps:
    """Owned native state. to_python() exports a copy, never a writable alias.

    Local operators, QR, Krylov and the entire two-way PS sweep execute in C++.
    Python remains responsible for model construction and optional observables.
    """

    def __init__(self):
        self._lock = threading.RLock()

    @classmethod
    def from_python(cls, mps, mpo, device=0, arithmetic=None):
        core = require()
        from renormalizer.mps import Mps, Mpo
        from renormalizer.utils import EvolveMethod

        if not isinstance(mps, Mps) or not isinstance(mpo, Mpo):
            raise NotImplementedError("native MPS engine requires an MPS/MpDm and a fixed MPO")
        if any(isinstance(x, str) for x in mps._mp + mpo._mp):
            raise NotImplementedError("disk-backed tensors retain the Python evolution path")
        if mps.evolve_config.method != EvolveMethod.tdvp_ps or mps.evolve_config.adaptive:
            raise NotImplementedError("native MPS engine requires fixed-step single-site TDVP-PS")
        if mps.dtype not in (np.dtype("float64"), np.dtype("complex128")):
            raise TypeError("native MPS engine currently computes in complex128")
        if mps.evolve_config.ivp_solver != "krylov":
            raise NotImplementedError("native engine requires Krylov")
        obj = cls()
        obj.context = core.Context(device)
        arithmetic = arithmetic or os.environ.get("RENO_NATIVE_ARITHMETIC", "standard")
        if arithmetic not in ("standard", "reference"):
            raise ValueError("native arithmetic must be standard or reference")
        if arithmetic == "reference":
            if mps.is_mpdm:
                raise NotImplementedError("reference arithmetic currently supports singleset MPS")
            configure_reference_arithmetic(obj.context)
        obj.template = mps.metacopy()
        obj.coeff = mps.coeff
        obj.template.dtype = np.dtype("complex128")
        obj.physical_shapes = [tuple(site.shape[1:-1]) for site in mps]
        tensors = []
        operators = []
        sigma = []
        for i, (site, op) in enumerate(zip(mps, mpo)):
            shape = site.shape
            data = np.asarray(site.array.reshape(shape[0], -1, shape[-1]), dtype=np.complex128)
            tensors.append(_import_owned_array(data, obj.context))
            w = np.asarray(op.array, dtype=np.complex128)
            if len(shape) == 4:
                ancilla = shape[2]
                w = np.einsum("xijy,ab->xiajby", w, np.eye(ancilla)).reshape(
                    w.shape[0], w.shape[1] * ancilla, w.shape[2] * ancilla, w.shape[3]
                )
            elif len(shape) != 3:
                raise NotImplementedError("only MPS and MpDm physical layouts are supported")
            operators.append(_import_owned_array(w, obj.context))
            sigma.append(charges(np.asarray(mps._get_sigmaqn(i)).reshape(-1, len(mps.qntot))))
        obj.state = core.MpsEngine(
            tensors,
            operators,
            [charges(x) for x in mps.qn],
            sigma,
            charges(mps.qntot),
            int(mps.qnidx),
            bool(mps.to_right),
        )
        if arithmetic == "reference":
            from .reference_plans import install_mps_plans

            obj.reference_plan_count = install_mps_plans(obj.context, mps, mpo)
        return obj

    def copy(self):
        with self._lock:
            out = type(self)()
            out.context = self.context
            out.template = self.template
            out.coeff = self.coeff
            out.physical_shapes = self.physical_shapes
            out.state = self.state.clone()
            if hasattr(self, "reference_plan_count"):
                out.reference_plan_count = self.reference_plan_count
        return out

    def step(self, dt):
        with self._lock:
            self.state.step(complex(dt))
            if np.iscomplex(dt):
                self.coeff /= abs(self.coeff)
        return self

    def evolve(self, dt):
        return self.copy().step(dt)

    def to_python(self):
        # Freeze both the coefficient and native state at one step boundary.
        # The native clone shares immutable site blocks until either state steps.
        with self._lock:
            state = self.state.clone()
            coeff = self.coeff
        out = self.template.metacopy()
        out.qn = [np.asarray(x, dtype=int) for x in state.bonds]
        out.qnidx = state.center
        out.to_right = state.to_right
        out.coeff = coeff
        for i, value in enumerate(state.export_sites()):
            a = value.to_numpy()
            out[i] = a.reshape((a.shape[0],) + self.physical_shapes[i] + (a.shape[-1],))
        from scipy import stats

        if state.last_iterations:
            out.evolve_config.stat = stats.describe(state.last_iterations)
        return out


class ExecutionGroup:
    """One ownership/context map for heterogeneous sets on CPU or multiple GPUs."""

    def __init__(self, devices):
        core = require()
        self.contexts = {device: core.Context(device) for device in dict.fromkeys(devices)}
        self.placement = list(devices)

    def vector(self, arrays):
        core = require()
        if len(arrays) != len(self.placement):
            raise ValueError("set count differs from placement")
        tensors = [
            core.Tensor.from_numpy(np.ascontiguousarray(x, dtype=np.complex128), self.contexts[d])
            for x, d in zip(arrays, self.placement)
        ]
        return core.BlockVector(tensors)

    def dense_operator(self, blocks, shapes):
        core = require()
        operator = core.CoupledOperator(
            [list(s) for s in shapes], [self.contexts[d] for d in self.placement]
        )
        for (target, source), matrix in blocks.items():
            a = np.ascontiguousarray(matrix, dtype=np.complex128)
            if a.shape != (int(np.prod(shapes[target])), int(np.prod(shapes[source]))):
                raise ValueError("coupling shape mismatch")
            tensor = core.Tensor.from_numpy(a, self.contexts[self.placement[target]])
            operator.add_term(target, source, core.DenseOperator(tensor))
        return operator

    def propagate(self, operator, initial, dt, rtol=1e-5, atol=1e-8):
        return require().block_krylov(operator, initial, complex(dt), 50, rtol, atol)
