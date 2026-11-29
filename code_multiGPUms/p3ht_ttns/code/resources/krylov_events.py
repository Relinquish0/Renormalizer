"""Instrument the frozen solver AST without changing numerical statements.

CUDA stream intervals include host gaps (not pure kernel timings), particularly
host-staged MPI inside matvec. Nested communication wall times are NOT additive
with these intervals. Completed events are queried, never synchronized in the
Lanczos loop. Event objects are recycled after completion.
"""
import ast
import contextlib
import copy
import functools
import hashlib
import inspect
import time


class Events:
    def __init__(self, xp):
        self.xp = xp
        self.pending = []
        self.pool = []
        self.device = {}
        self.host = {}

    def drain(self):
        remaining = []
        for label, start, end in self.pending:
            if end.done:
                item = self.device.setdefault(label, {"seconds": 0., "calls": 0})
                item["seconds"] += self.xp.cuda.get_elapsed_time(start, end) / 1000.
                item["calls"] += 1
                self.pool.append((start, end))
            else:
                remaining.append((label, start, end))
        self.pending = remaining

    @contextlib.contextmanager
    def phase(self, label):
        pair = self.pool.pop() if self.pool else (self.xp.cuda.Event(), self.xp.cuda.Event())
        start, end = pair
        start.record()
        try:
            yield
        finally:
            end.record()
            self.pending.append((label, start, end))
            # Query only; the norm/vdot scalar conversions already synchronize.
            if len(self.pending) >= 16:
                self.drain()

    def host_wrap(self, fn, label):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            t = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                item = self.host.setdefault(label, {"seconds": 0., "calls": 0})
                item["seconds"] += time.perf_counter() - t
                item["calls"] += 1
        return wrapped


def instrument_solver(module, events):
    """Wrap selected original statements; assert unwrapping restores exact AST."""
    source = inspect.getsource(module.expm_krylov_distributed)
    tree = ast.parse(source)
    original = ast.dump(tree, include_attributes=False)
    labels = {
        "w = matvec(vj)": "hamiltonian_action_including_halo",
        "alpha[j] = vdot(w, vj)": "alpha_projection_including_reduction",
        "beta[j] = norm(w)": "residual_norm_including_reduction",
        "nrmv = norm(v_local)": "initial_norm",
        "v_local = v_local / nrmv": "initial_scale",
        "_set_basis_row(basis_chunks, 0, v_local)": "initial_basis_write",
        "_set_basis_row(basis_chunks, j + 1, w / beta[j])": "basis_normalize_write",
    }
    targets = {ast.dump(ast.parse(s).body[0], include_attributes=False): label
               for s, label in labels.items()}
    class Add(ast.NodeTransformer):
        def visit(self, node):
            label = targets.get(ast.dump(node, include_attributes=False)) if isinstance(node, ast.stmt) else None
            if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "w":
                label = "three_term_recurrence"
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "local_converged" for t in node.targets):
                label = "convergence_allclose"
            if label:
                result = ast.With(items=[ast.withitem(context_expr=ast.Call(
                    func=ast.Attribute(value=ast.Name(id="_events", ctx=ast.Load()), attr="phase", ctx=ast.Load()),
                    args=[ast.Constant(value=label)], keywords=[]), optional_vars=None)], body=[node], type_comment=None)
                return ast.copy_location(result, node)
            return super().visit(node)
    tree = Add().visit(tree)
    class Remove(ast.NodeTransformer):
        def visit_With(self, node):
            return self.visit(node.body[0])
    assert ast.dump(Remove().visit(copy.deepcopy(tree)), include_attributes=False) == original
    ast.fix_missing_locations(tree)
    module._events = events
    exec(compile(tree, inspect.getfile(module), "exec"), module.__dict__)
    # _combine includes tiny CPU diagonalization and GPU basis reconstruction.
    combine = module._combine
    @functools.wraps(combine)
    def combine_events(*args, **kwargs):
        with events.phase("projected_exponential_reconstruction"):
            return combine(*args, **kwargs)
    module._combine = combine_events
    for name in ("_allreduce_scalar", "_all_true", "_any_true"):
        setattr(module, name, events.host_wrap(getattr(module, name), name))
    module.Halo.exchange = events.host_wrap(module.Halo.exchange, "halo_host_staging_and_wait")
    module._expm_krylov_coeff = events.host_wrap(module._expm_krylov_coeff, "small_projected_exponential")
    return hashlib.sha256(source.encode()).hexdigest()
