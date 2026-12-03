"""Optional native coupled local propagation for the Multiset tree reference.

The tree traversal and QR remain in Python. Constants and a pairwise contraction
plan cross the boundary once per local solve; all Lanczos matvecs run in C++.
RENO_MULTISET_CORE=python (default), native, or auto. A comma-separated
RENO_MULTISET_DEVICES assigns one CPU (-1) or CUDA device per electronic set.
"""
import os
import warnings
from functools import lru_cache

import numpy as np
import opt_einsum as oe

from .engine import ExecutionGroup, available, require


@lru_cache(maxsize=8)
def _group(devices):
    return ExecutionGroup(devices)


@lru_cache(maxsize=512)
def _path(equation, shapes):
    path, _ = oe.contract_path(equation, *shapes, shapes=True, optimize="greedy")
    return tuple(tuple(pair) for pair in path)


def clear_execution_cache():
    """Release cached device contexts and shape-only plans between workloads."""
    _group.cache_clear()
    _path.cache_clear()


def _host(value):
    return value.get() if hasattr(value, "get") else np.asarray(value)


def _tensor(value, context):
    core = require()
    if hasattr(value, "__cuda_array_interface__"):
        import cupy

        if context.device < 0:
            value = value.get()
        else:
            return core.Tensor.from_cuda(
                cupy.asarray(value, dtype=np.complex128).copy(order="C"), context
            )
    return core.Tensor.from_numpy(np.asarray(value, dtype=np.complex128).copy(order="C"), context)


def propagate(hop, initial, dt):
    """Return (array, iterations), or None for the explicitly selected fallback."""
    mode = os.environ.get("RENO_MULTISET_CORE", "python")
    if mode not in ("python", "native", "auto"):
        raise ValueError("RENO_MULTISET_CORE must be python, native, or auto")
    if mode == "python":
        return None
    if not available():
        if mode == "native":
            require()
        warnings.warn("native Multiset engine unavailable; using Python", RuntimeWarning)
        return None
    nset = initial.shape[0]
    default = "0" if hasattr(initial, "__cuda_array_interface__") else "-1"
    devices = tuple(int(x) for x in os.environ.get("RENO_MULTISET_DEVICES", default).split(","))
    if len(devices) == 1:
        devices *= nset
    if len(devices) != nset:
        raise ValueError("RENO_MULTISET_DEVICES must specify one device or one per set")
    group = _group(devices)
    core = require()
    shape = hop.native_shape
    contexts = [group.contexts[d] for d in devices]
    operator = core.CoupledOperator([list(shape)] * nset, contexts)
    for spec in hop.native_specs:
        arrays = spec["dynamic_args"] + spec["native_constants"]
        labels = spec["native_labels"]
        symbols = dict.fromkeys(label for axes in labels for label in axes)
        # Compact integer labels also avoid relying on Python object identities in C++.
        symbols = {label: i for i, label in enumerate(symbols)}
        native_labels = [[symbols[x] for x in axes] for axes in labels]
        output = [symbols[x] for x in spec["native_output"]]
        alpha = _host(spec["alpha_idx"])
        beta = _host(spec["beta_idx"])
        for pair in range(spec["n_pairs"]):
            target, source = int(alpha[pair]), int(beta[pair])
            values = [_tensor(a[pair], contexts[target]) for a in arrays]
            # Plan by shapes, once per pair/local solve; never during a matvec.
            equation = ",".join("".join(oe.get_symbol(i) for i in axes) for axes in native_labels)
            equation += "->" + "".join(oe.get_symbol(i) for i in output)
            path = _path(equation, tuple(tuple(v.shape) for v in values) + (tuple(shape),))
            operator.add_term(
                target, source, core.GraphOperator(values, list(shape), native_labels, output, path)
            )
    vector = core.BlockVector(
        [_tensor(initial[i].reshape(shape), contexts[i]) for i in range(nset)]
    )
    value, iterations = core.block_krylov(operator, vector, complex(dt), 50, 1e-8, 1e-10)
    # The current reference tree owns host node arrays. Export once per local solve.
    return np.stack([part.to_numpy() for part in value.parts]).ravel(), iterations


def propagate_mps(groups, initial, shape, nset, dt, offset=0):
    """Adapt legacy Multiset-MPS/MPDM pair blocks to the same execution graph."""
    if os.environ.get("RENO_MULTISET_CORE", "python") == "python":
        return None
    from types import SimpleNamespace

    specs = []
    for group in groups:
        if group["nsite"] == 0:
            equation = "abc,lbk,ck->al"
        elif len(shape) == 3:
            equation = "abc,lfk,bdef,cek->adl"
        elif len(shape) == 4:
            equation = "abc,lfk,bdef,cegk->adgl"
        else:
            raise ValueError("Unsupported Multiset local layout")
        inputs, output = equation.split("->")
        specs.append(
            dict(
                native_labels=[list(x) for x in inputs.split(",")],
                native_output=list(output),
                dynamic_args=(group["L"], group["R"]),
                native_constants=() if group["nsite"] == 0 else (group["W"],),
                alpha_idx=group["alpha_idx"],
                beta_idx=group["beta_idx"],
                n_pairs=group["n_pairs"],
            )
        )
    if offset:
        axes = list(range(len(shape)))
        specs.append(
            dict(
                native_labels=[[], axes],
                native_output=axes,
                dynamic_args=(np.full(nset, -offset, dtype=complex),),
                native_constants=(),
                alpha_idx=np.arange(nset),
                beta_idx=np.arange(nset),
                n_pairs=nset,
            )
        )
    hop = SimpleNamespace(native_specs=specs, native_shape=tuple(shape))
    return propagate(hop, initial.reshape((nset,) + tuple(shape)), dt)
