"""Benchmark adapter for existing native GraphOperator; Python TTNS sweep retained.

The external matched benchmark supplies the SVD and Lanczos policy unchanged.
This adapter only compiles its effective Hamiltonian contractions into C++.
"""
import hashlib
from functools import lru_cache
from pathlib import Path
import numpy as np
import opt_einsum as oe


@lru_cache(maxsize=256)
def _planned_path(equation, shapes, optimize):
    path, _ = oe.contract_path(equation, *shapes, shapes=True, optimize=optimize)
    return tuple(tuple(pair) for pair in path)


def install(gpu, verify=False):
    from renormalizer._core.engine import require
    from renormalizer.mps.backend import xp
    from renormalizer.tn import hop_expr
    core = require()
    context = core.Context(0 if gpu else -1)
    original = hop_expr._contract_expression
    stats = dict(graphs=0, applications=0, verified_applications=0,
                 maximum_local_relative_error=0.0,
                 binary_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest())

    def upload(value):
        if gpu:
            return core.Tensor.from_cuda(xp.ascontiguousarray(xp.asarray(value, dtype=xp.complex128)), context)
        return core.Tensor.from_numpy(np.asarray(value, dtype=np.complex128), context)

    def expression(args, shape, inputs, outputs):
        # Match the reference optimizer and retain the operand/output ordering.
        from collections import namedtuple
        dummy = namedtuple('ShapeOnly', 'shape')
        equation, tensors = oe.parser.convert_interleaved_input(
            list(args) + [dummy(tuple(shape)), inputs, outputs])
        shapes = [tuple(t.shape) for t in tensors]
        count = len(shapes)
        optimize = 'optimal' if count <= 15 else 'dp' if count <= 25 else 'auto-hq'
        path = _planned_path(equation, tuple(shapes), optimize)
        stats['plan_cache'] = _planned_path.cache_info()._asdict()
        lhs, rhs = equation.split('->')
        labels = lhs.split(',')
        symbols = {symbol: i for i, symbol in enumerate(dict.fromkeys(''.join(labels)+rhs))}
        graph = core.GraphOperator([upload(t) for t in tensors[:-1]], list(shape),
                                   [[symbols[c] for c in term] for term in labels],
                                   [symbols[c] for c in rhs], [list(p) for p in path])
        reference = original(args, shape, inputs, outputs) if verify else None
        stats['graphs'] += 1

        def action(value):
            result = graph.apply(upload(value))
            out = xp.asarray(result) if gpu else result.to_numpy()
            stats['applications'] += 1
            if reference is not None:
                expected = reference(value)
                norm = float(xp.linalg.norm(expected))
                error = float(xp.linalg.norm(out-expected)) / max(norm, 1e-300)
                if not np.isfinite(error) or error > 1e-11:
                    raise ArithmeticError('Native local contraction differs: %g' % error)
                stats['maximum_local_relative_error'] = max(stats['maximum_local_relative_error'], error)
                stats['verified_applications'] += 1
            return out
        return action

    hop_expr._contract_expression = expression
    return stats, context
