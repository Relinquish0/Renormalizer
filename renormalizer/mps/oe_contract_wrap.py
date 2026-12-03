# wraps opt_einsum contraction to show memory errors
import logging
import os
from collections import namedtuple
from functools import lru_cache

import opt_einsum as oe
import numpy as np

from renormalizer.mps.backend import MEMORY_ERRORS, ARRAY_TYPES, xp


logger = logging.getLogger(__name__)

_ShapeOnly = namedtuple('_ShapeOnly', ['shape'])
_DETERMINISTIC_OPTIMIZERS = frozenset((
    'optimal', 'dp', 'dynamic-programming', 'greedy',
    'branch-all', 'branch-2', 'branch-1', 'auto',
))


def _cache_enabled(kwargs, expression=False):
    """Unusual/custom options and GPU execution keep the original code path."""
    allowed = {'optimize', 'memory_limit', 'use_blas'}
    allowed |= {'constants'} if expression else {'out', 'backend'}
    optimize = kwargs.get('optimize')
    return (os.environ.get('RENO_OE_PATH_CACHE', '1') == '1'
            and set(kwargs) <= allowed
            and isinstance(optimize, str) and optimize in _DETERMINISTIC_OPTIMIZERS
            and kwargs.get('backend', 'auto') in ('auto', 'numpy')
            and isinstance(kwargs.get('use_blas', True), bool)
            and isinstance(kwargs.get('memory_limit'), (type(None), int, float, str)))


def _canonical_equation(args):
    # Resolve implicit output and ellipses before relabelling. Preserve operand,
    # axis and output order; only remove spelling / object identity from labels.
    inputs, output, operands = oe.parser.parse_einsum_input(args)
    symbols = {}
    def rename(term):
        for char in term:
            if char not in symbols:
                symbols[char] = oe.get_symbol(len(symbols))
        return ''.join(symbols[char] for char in term)
    equation = ','.join(rename(term) for term in inputs.split(',')) + '->' + rename(output)
    return equation, operands


def _metadata(operands):
    # No array or device object is stored in the cache key.
    return tuple((x.dtype.str, tuple(x.strides)) if type(x) is np.ndarray else None for x in operands)


@lru_cache(maxsize=256)
def _cached_expression(equation, shapes, metadata, optimize, memory_limit, use_blas):
    # With no constants and CPU NumPy execution this object holds only the
    # contraction metadata. Every invocation supplies ALL current arrays.
    return oe.contract_expression(equation, *shapes, optimize=optimize,
                                  memory_limit=memory_limit, use_blas=use_blas)


@lru_cache(maxsize=256)
def _cached_path(equation, shapes, metadata, constants, optimize, memory_limit, use_blas):
    path, _ = oe.contract_path(equation, *shapes, shapes=True, optimize=optimize,
                               memory_limit=memory_limit, use_blas=use_blas)
    return tuple(tuple(step) for step in path)


def clear_path_cache():
    """Release cached metadata and reset hit/miss counters."""
    _cached_expression.cache_clear()
    _cached_path.cache_clear()


def path_cache_info():
    """Separate counts for constant-free execution and constant-bound planning."""
    return {'expressions': _cached_expression.cache_info()._asdict(),
            'paths': _cached_path.cache_info()._asdict()}


def _contract_cached(args, kwargs):
    equation, operands = _canonical_equation(args)
    if not all(type(x) is np.ndarray for x in operands):
        return oe.contract(*args, **kwargs)
    shapes = tuple(tuple(x.shape) for x in operands)
    expr = _cached_expression(equation, shapes, _metadata(operands),
                              kwargs['optimize'], kwargs.get('memory_limit'), kwargs.get('use_blas', True))
    return expr(*operands, out=kwargs.get('out'), backend='numpy')


def _expression_cached(args, kwargs):
    # Expression constants must be bound afresh. Never cache an expression
    # containing an environment tensor, even if its shape is unchanged.
    if not args or not isinstance(args[0], str):
        return oe.contract_expression(*args, **kwargs)
    constants = kwargs.get('constants', ())
    if not isinstance(constants, (list, tuple)) or not all(type(i) is int for i in constants):
        return oe.contract_expression(*args, **kwargs)
    if len(set(constants)) != len(constants) or any(i < 0 or i >= len(args)-1 for i in constants):
        return oe.contract_expression(*args, **kwargs)
    arrays = args[1:]
    if any(type(arrays[i]) is not np.ndarray for i in constants):
        return oe.contract_expression(*args, **kwargs)
    dummy = tuple(x if i in constants else _ShapeOnly(tuple(x)) for i, x in enumerate(arrays))
    equation, operands = _canonical_equation((args[0],) + dummy)
    shapes = tuple(tuple(x.shape) for x in operands)
    path = _cached_path(equation, shapes, _metadata(operands), tuple(constants),
                        kwargs['optimize'], kwargs.get('memory_limit'), kwargs.get('use_blas', True))
    options = dict(kwargs, optimize=list(path))
    return oe.contract_expression(equation, *arrays, **options)


def log_error(e, args, kwargs):
    logger.exception(e)
    logger.fatal("The arguments are:")
    for i, arg in enumerate(args):
        if isinstance(arg, ARRAY_TYPES):
            logger.fatal(f"{i} Array type: {type(arg)}, shape:{arg.shape}")
        else:
            logger.fatal(f"{i} Non-array argument: {arg}")
    for k, v in kwargs.items():
        logger.fatal(f"{k}: {v}")


def update_kwargs(args, kwargs):
    # in Reno, the expressions are usually simple (at most 10 tensors involved)
    # Yet the performance requirement is critical - we frequently hit the memory limit
    if "optimize" not in kwargs:
        if len(args) <= 15:
            algo = "optimal"
        elif len(args) <= 25:
            algo = "dp"
        else:
            algo = "auto-hq"
        # modify in-place
        kwargs["optimize"] = algo

def oe_contract(*args, **kwargs):
    update_kwargs(args, kwargs)
    try:
        if _cache_enabled(kwargs):
            return _contract_cached(args, kwargs)
        return oe.contract(*args, **kwargs)
    except MEMORY_ERRORS as e:
        logger.fatal("Out of memory error calling oe.contract")
        log_error(e, args, kwargs)
        raise e


def oe_contract_expression(*args, **kwargs):
    update_kwargs(args, kwargs)
    expr = _expression_cached(args, kwargs) if _cache_enabled(kwargs, expression=True) else oe.contract_expression(*args, **kwargs)
    def expr_wrapped(matrix: xp.ndarray, *args2, **kwargs2):
        try:
            return expr(matrix, *args2, **kwargs2)
        except MEMORY_ERRORS as e:
            logger.fatal("Out of memory error calling oe contract expression")
            log_error(e, args, kwargs)
            logger.fatal(f"Input matrix type: {type(matrix)}, shape: {matrix.shape}")
            raise e
    return expr_wrapped
