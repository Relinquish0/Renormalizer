"""Optional CPU contraction plans. Importing this module never builds an extension."""
import importlib
import operator
import os
from functools import lru_cache
import numpy as np

try:
    _native = importlib.import_module(__name__ + '._native')
    _native_error = None
except ImportError as exc:
    _native = None
    _native_error = str(exc)


def native_available():
    return _native is not None


def native_status():
    return {'available': native_available(), 'error': _native_error,
            'blas_library': getattr(_native, 'blas_library', None)}


def _axes(axes, shape):
    result = tuple(operator.index(x) for x in axes)
    result = tuple(x + len(shape) if x < 0 else x for x in result)
    if len(set(result)) != len(result) or any(x < 0 or x >= len(shape) for x in result):
        raise ValueError('invalid or duplicate contraction axes')
    return result


class ContractionSequence:
    """Immutable-shape plan of pairwise tensordot steps.

    Each step is (left_index, right_index, left_axes, right_axes). Consumed
    operands are removed and their result appended, as in multi_tensor_contract.
    No input data is cached. Do not mutate inputs concurrently during execution.
    """
    def __init__(self, shapes, steps, dtype, backend='auto'):
        if backend not in ('auto', 'python', 'native'):
            raise ValueError('backend must be auto, python or native')
        self.shapes = tuple(tuple(operator.index(n) for n in s) for s in shapes)
        if any(n < 0 for s in self.shapes for n in s):
            raise ValueError('negative dimension')
        self.dtype = np.dtype(dtype)
        if self.dtype not in tuple(map(np.dtype, ('float32','float64','complex64','complex128'))) or not self.dtype.isnative:
            raise TypeError('only native-endian float32/64 and complex64/128 are supported')
        current = list(self.shapes)
        normalized = []
        for left, right, la, ra in steps:
            left, right = operator.index(left), operator.index(right)
            if left == right or min(left,right) < 0 or max(left,right) >= len(current):
                raise ValueError('invalid operand indices')
            a, b = current[left], current[right]
            la, ra = _axes(la, a), _axes(ra, b)
            if len(la) != len(ra) or any(a[i] != b[j] for i,j in zip(la,ra)):
                raise ValueError('contracted dimensions differ')
            shape = tuple(n for i,n in enumerate(a) if i not in la) + tuple(n for i,n in enumerate(b) if i not in ra)
            normalized.append((left,right,la,ra))
            for i in sorted((left,right), reverse=True):
                current.pop(i)
            current.append(shape)
        if not normalized or len(current) != 1:
            raise ValueError('plan must reduce to one output')
        self.steps = tuple(normalized)
        self.output_shape = current[0]
        self.backend = 'native' if backend == 'auto' and native_available() else ('python' if backend == 'auto' else backend)
        if self.backend == 'native' and not native_available():
            raise RuntimeError('native extension unavailable: ' + str(_native_error))
        if self.backend == 'native' and 'ILP64' in os.environ.get('MKL_INTERFACE_LAYER', '').upper():
            raise RuntimeError('native core requires LP64 CBLAS, not MKL ILP64')
        self._plan = _native.Plan(self.shapes, self.steps, self.dtype.name) if self.backend == 'native' else None

    def execute_with_info(self, inputs, out=None, workspace=None):
        if workspace is not None:
            raise NotImplementedError('external workspace is not supported in this version')
        inputs = list(inputs)
        if len(inputs) != len(self.shapes):
            raise ValueError('wrong number of inputs')
        for x, shape in zip(inputs, self.shapes):
            if not isinstance(x, np.ndarray):
                raise TypeError('inputs must be CPU NumPy arrays; no implicit conversion')
            if x.dtype != self.dtype:
                raise TypeError('dtype differs from plan')
            if x.shape != shape:
                raise ValueError('shape differs from plan')
        if out is not None:
            if not isinstance(out, np.ndarray) or out.dtype != self.dtype:
                raise TypeError('out must be a NumPy array with the plan dtype')
            if out.shape != self.output_shape or not out.flags.c_contiguous or not out.flags.writeable:
                raise ValueError('out must have the output shape and be writable C-contiguous')
            if any(np.may_share_memory(x,out) for x in inputs):
                raise ValueError('out may overlap an input')
        if self._plan is not None:
            value, copied = self._plan.execute(inputs)
        else:
            for left,right,la,ra in self.steps:
                value = np.tensordot(inputs[left], inputs[right], axes=(la,ra))
                for i in sorted((left,right), reverse=True):
                    inputs.pop(i)
                inputs.append(value)
            copied = None  # NumPy packing is internal and not measured here.
        if out is not None:
            np.copyto(out,value); value = out
        return value, {'backend': self.backend, 'packed_bytes': copied,
                       'out_copy_bytes': value.nbytes if out is not None else 0}

    def execute(self, inputs, out=None, workspace=None):
        return self.execute_with_info(inputs, out=out, workspace=workspace)[0]


class ContractionPlan(ContractionSequence):
    """Reusable NumPy tensordot-compatible two-input plan (explicit axis lists)."""
    def __init__(self, axes, shapes, dtype, backend='auto'):
        if len(shapes) != 2 or len(axes) != 2:
            raise ValueError('two shapes and two axis lists are required')
        super().__init__(shapes, [(0,1,axes[0],axes[1])], dtype, backend)


@lru_cache(maxsize=128)
def _path_plan(path, shapes, dtype, backend):
    steps = []
    for indices, expression in path:
        lhs, output = expression.replace(' ', '').split('->')
        a,b = lhs.split(',')
        if len(set(a)) != len(a) or len(set(b)) != len(b):
            raise ValueError('diagonal/repeated labels are not supported')
        removed = [s for s in a if s in b and s not in output]
        natural = ''.join(s for s in a if s not in removed) + ''.join(s for s in b if s not in removed)
        if natural != output or len(set(natural)) != len(natural):
            raise ValueError('path requires unsupported output permutation or shared free labels')
        steps.append((*indices, tuple(a.index(s) for s in removed), tuple(b.index(s) for s in removed)))
    return ContractionSequence(shapes,steps,dtype,backend)


def execute_path(path, inputs, backend='auto'):
    """Execute a supported fixed pairwise path, caching only shape/axis metadata."""
    if not inputs or not all(isinstance(x,np.ndarray) for x in inputs):
        raise TypeError('CPU NumPy arrays required')
    if any(x.dtype != inputs[0].dtype for x in inputs):
        raise TypeError('all inputs must have identical dtype')
    frozen = tuple((tuple(indices),expression) for indices,expression in path)
    plan = _path_plan(frozen,tuple(x.shape for x in inputs),inputs[0].dtype.str,backend)
    return plan.execute(inputs)
