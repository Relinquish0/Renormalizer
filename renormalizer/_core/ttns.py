"""Optional persistent singleset TTNS execution.

The matched-svd-v1 policy preserves the published lattice benchmark's fixed-rank
SVD, Lanczos residual criterion and reversed backward traversal. Normal TTNS
evolve and its Python fallback are unchanged. Planning uses shapes/labels only;
no Python numerical callback or tensor is retained by the C++ sweep program.
"""
from functools import lru_cache
import threading
import numpy as np
import opt_einsum as oe

from .engine import require


def available():
    try:
        core = require()
        return hasattr(core, "TtnsEngine") and hasattr(core.Context, "set_cache_limit")
    except RuntimeError:
        return False


@lru_cache(maxsize=256)
def _plan(equation, shapes):
    expression = oe.contract_expression(equation, *shapes, optimize="optimal")
    result = []
    for indices, removed, equation_step, _, _ in expression.contraction_list:
        if len(indices) != 2:
            raise NotImplementedError("native TTNS needs binary contractions")
        left, right = equation_step.split("->")[0].split(",")
        output = equation_step.split("->")[1]
        if any(left.count(x) != 1 or right.count(x) != 1 for x in removed):
            raise NotImplementedError("native TTNS does not support diagonal/hyperedge contractions")
        natural = "".join(c for c in left+right if c not in removed)
        result.append((indices[0], indices[1], [left.index(c) for c in removed],
                       [right.index(c) for c in removed], [natural.index(c) for c in output]))
    return result


class _Compiler:
    def __init__(self, state, operator):
        from renormalizer.tn.tree import TTNEnviron
        self.state, self.operator = state, operator
        self.env = TTNEnviron(state, operator, build_environ=False)
        self.nodes = state.node_list
        self.n = len(self.nodes)
        self.shapes = [tuple(node.shape) for node in self.nodes]
        self.shapes += [tuple(node.shape) for node in operator.node_list] + [(1, 1, 1)]
        self.up, self.down = {}, {0: 2*self.n}
        for i in range(1, self.n):
            shape = (self.shapes[i][-1], self.shapes[self.n+i][-1], self.shapes[i][-1])
            self.up[i], self.down[i] = self.add(shape), self.add(shape)
        self.persistent = len(self.shapes)
        self.code = []

    def add(self, shape):
        index = len(self.shapes)
        self.shapes.append(tuple(map(int, shape)))
        return index

    def transform(self, source, permutation=None, shape=None, dest=None):
        current = self.shapes[source]
        if permutation is not None:
            current = tuple(current[i] for i in permutation)
        if shape is not None:
            assert np.prod(current) == np.prod(shape)
            current = tuple(shape)
        if dest is None:
            dest = self.add(current)
        if current != self.shapes[dest]:
            raise NotImplementedError("native TTNS requires structurally fixed ranks")
        instruction = dict(kind="transform", inputs=[source], outputs=[dest])
        if permutation is not None:
            instruction['permutation'] = list(permutation)
        if shape is not None:
            instruction['shape'] = list(shape)
        self.code.append(instruction)
        return dest

    def conjugate(self, source):
        dest = self.add(self.shapes[source])
        self.code.append(dict(kind="conjugate", inputs=[source], outputs=[dest]))
        return dest

    def contraction(self, inputs, labels, output, dest=None, evolve=None):
        symbols, dimensions = {}, {}
        for source, axes in zip(inputs, labels):
            assert len(axes) == len(self.shapes[source])
            for axis, size in zip(axes, self.shapes[source]):
                if axis not in symbols:
                    symbols[axis] = oe.get_symbol(len(symbols))
                if axis in dimensions and dimensions[axis] != size:
                    raise ValueError("TTNS contraction dimensions differ")
                dimensions[axis] = size
        equation = ','.join(''.join(symbols[x] for x in axes) for axes in labels)
        equation += '->' + ''.join(symbols[x] for x in output)
        shape = tuple(dimensions[x] for x in output)
        if dest is None:
            dest = self.add(shape)
        if self.shapes[dest] != shape:
            raise NotImplementedError("native TTNS needs fixed output shapes")
        instruction = dict(kind="contract" if evolve is None else "evolve",
                           inputs=inputs, outputs=[dest],
                           plan=_plan(equation, tuple(self.shapes[i] for i in inputs)))
        if evolve is not None:
            instruction.update(node=evolve[0], sign=evolve[1])
        self.code.append(instruction)
        return dest

    def split(self, node, axis):
        shape = self.shapes[node]
        perm = [i for i in range(len(shape)) if i != axis]+[axis]
        moved = tuple(shape[i] for i in perm)
        m, n = int(np.prod(moved[:-1])), moved[-1]
        if min(m, n) != n:
            raise NotImplementedError("native TTNS currently requires sanitized fixed ranks")
        matrix = self.transform(node, perm, (m, n))
        u, r = self.add((m, n)), self.add((n, n))
        self.code.append(dict(kind="svd", inputs=[matrix], outputs=[u, r]))
        shaped = self.transform(u, shape=moved)
        self.transform(shaped, [perm.index(i) for i in range(len(shape))], dest=node)
        return r

    def parent_merge(self, child, v):
        parent = self.state.node_idx[self.nodes[child].parent]
        axis = self.nodes[child].idx_as_child
        labels = self.state.get_node_indices(self.nodes[parent])
        new = ('_native_ttns_merge', len(self.code))
        output = list(labels)
        output[axis] = new
        self.contraction([parent, v], [labels, [labels[axis], new]], output, parent)

    def child_merge(self, parent, axis, v):
        child = self.state.node_idx[self.nodes[parent].children[axis]]
        labels = self.state.get_node_indices(self.nodes[child])
        new = ('_native_ttns_merge', len(self.code))
        output = list(labels[:-1])+[new]
        self.contraction([child, v], [labels, [labels[-1], new]], output, child)

    def push_child(self, parent, axis):
        r = self.split(parent, axis)
        v = self.transform(r, [1, 0])
        self.child_merge(parent, axis, v)

    def push_parent(self, child):
        r = self.split(child, len(self.shapes[child])-1)
        self.parent_merge(child, self.transform(r, [1, 0]))

    def environment(self, node, child_axis=None):
        if node == 0 and child_axis is None:
            return
        snode, enode = self.nodes[node], self.env.node_list[node]
        inputs, labels = [], []
        for axis, child in enumerate(snode.children):
            if axis == child_axis:
                continue
            inputs.append(self.up[self.state.node_idx[child]])
            labels.append(self.env.get_child_indices(enode, axis, self.state, self.operator))
        if child_axis is not None:
            inputs.append(self.down[node])
            labels.append(self.env.get_parent_indices(enode, self.state, self.operator))
        inputs += [self.conjugate(node), self.n+node, node]
        labels += [self.state.get_node_indices(snode, conj=True),
                   self.operator.get_node_indices(self.operator.node_list[node]),
                   self.state.get_node_indices(snode, ttno=self.operator)]
        if child_axis is None:
            output = self.env.get_parent_indices(enode, self.state, self.operator)
            dest = self.up[node]
        else:
            output = self.env.get_child_indices(enode, child_axis, self.state, self.operator)
            dest = self.down[self.state.node_idx[snode.children[child_axis]]]
        self.contraction(inputs, labels, output, dest)

    def evolve_site(self, node):
        snode, enode = self.nodes[node], self.env.node_list[node]
        inputs = [self.up[self.state.node_idx[c]] for c in snode.children]+[self.down[node], self.n+node, node]
        labels = [self.env.get_child_indices(enode, axis, self.state, self.operator)
                  for axis in range(len(snode.children))]
        labels += [self.env.get_parent_indices(enode, self.state, self.operator),
                   self.operator.get_node_indices(self.operator.node_list[node]),
                   self.state.get_node_indices(snode, ttno=self.operator)]
        output = self.state.get_node_indices(snode, conj=True)
        self.contraction(inputs, labels, output, node, (node, 1))

    def evolve_bond(self, child, matrix):
        enode = self.env.node_list[child]
        left = self.env.get_child_indices(enode.parent, enode.idx_as_child, self.state, self.operator)
        right = self.env.get_parent_indices(enode, self.state, self.operator)
        right[0] = tuple(list(right[0])+['hop0_conj'])
        right[2] = tuple(list(right[2])+['hop0'])
        return self.contraction([self.up[child], self.down[child], matrix],
                                [left, right, [left[2], right[2]]], [left[0], right[0]],
                                evolve=(child, -1))

    def forward(self, node):
        for axis, child in enumerate(self.nodes[node].children):
            self.push_child(node, axis)
            self.environment(node, axis)
            self.forward(self.state.node_idx[child])
        self.evolve_site(node)
        if node:
            r = self.split(node, len(self.shapes[node])-1)
            self.environment(node)
            evolved = self.evolve_bond(node, r)
            self.parent_merge(node, self.transform(evolved, [1, 0]))

    def backward(self, node):
        self.evolve_site(node)
        for axis in reversed(range(len(self.nodes[node].children))):
            child = self.state.node_idx[self.nodes[node].children[axis]]
            r = self.split(node, axis)
            self.environment(node, axis)
            evolved = self.evolve_bond(child, self.transform(r, [1, 0]))
            self.child_merge(node, axis, evolved)
            self.backward(child)
            self.push_parent(child)
            self.environment(child)

    def compile(self):
        for snode in self.state.postorder_list():
            self.environment(self.state.node_idx[snode])
        for node, snode in enumerate(self.nodes):
            for axis in range(len(snode.children)):
                self.environment(node, axis)
        self.forward(0)
        self.backward(0)
        # Pure derived-environment stores can be overwritten before any read.
        # Eliminate only such dead work. Every SVD and local propagation is an
        # observable algorithm stage and is retained in its original order.
        self.planned_count = len(self.code)
        live = set(range(self.n))
        kept = []
        for instruction in reversed(self.code):
            if instruction['kind'] in ('svd', 'evolve') or live.intersection(instruction['outputs']):
                kept.append(instruction)
                live.difference_update(instruction['outputs'])
                live.update(instruction['inputs'])
        self.code = list(reversed(kept))
        return self.code


class NativeTtns:
    """Persistent complete C++ fixed-SVD singleset TTNS sweep.

    Explicit matched-svd-v1 mode, currently for zero-QN, fixed ranks, complex128,
    constant operators and real timesteps. Unsupported requests are explicit;
    existing TTNS.evolve remains the Python fallback and is never patched here.
    """
    @classmethod
    def from_python(cls, state, operator, device=0, *, policy, cache_bytes=4*1024**3,
                    reuse_workspace=True, strided_gemm=True):
        from renormalizer.tn import TTNS, TTNO
        from renormalizer.utils import EvolveMethod
        if type(state) is not TTNS or type(operator) is not TTNO:
            raise NotImplementedError("native TTNS currently supports singleset only")
        if policy not in ("matched-svd-v1", "python-svd-v2"):
            raise NotImplementedError("select a supported fixed-SVD policy explicitly")
        if state.evolve_config.method != EvolveMethod.tdvp_ps or state.evolve_config.adaptive:
            raise NotImplementedError("native TTNS needs fixed-step single-site TDVP-PS")
        if any(np.any(n.qn) for n in state.node_list) or np.any(state.qntot):
            raise NotImplementedError("nonzero QN TTNS retains the Python implementation")
        if any(np.any(b.sigmaqn) for node in state.basis.node_list for b in node.basis_sets):
            raise NotImplementedError("nonzero physical QN TTNS retains the Python implementation")
        if any(np.asarray(n.tensor).dtype not in (np.dtype('float64'), np.dtype('complex128'))
               for n in state.node_list+operator.node_list):
            raise TypeError("native TTNS currently requires float64 / complex128")
        if len(state.node_list) != len(operator.node_list):
            raise ValueError("TTNS / TTNO topology differs")
        parents = lambda tree: [-1 if n.parent is None else tree.node_idx[n.parent] for n in tree.node_list]
        if parents(state) != parents(operator):
            raise ValueError("TTNS / TTNO topology differs")
        state.check_canonical()
        core = require()
        if not hasattr(core, 'TtnsEngine') or not hasattr(core.Context, 'set_cache_limit'):
            raise RuntimeError("Rebuild the native engine with TTNS support")
        out = cls()
        out._lock = threading.RLock()
        out.context = core.Context(device)
        if hasattr(out.context, 'strided_gemm'):
            out.context.strided_gemm = bool(strided_gemm)
        if cache_bytes < 0:
            raise ValueError("cache_bytes must be nonnegative")
        out.context.set_cache_limit(int(cache_bytes) if device >= 0 else min(int(cache_bytes), 512*1024**2))
        out._template = state.metacopy()
        out._qns = [node.qn.copy() for node in state.node_list]
        out._site_shapes = [tuple(node.shape) for node in state.node_list]
        out._parents = parents(state)
        out._children = [[state.node_idx[c] for c in node.children] for node in state.node_list]
        out._observation_plans = {}
        out._coeff = state.coeff
        compiler = _Compiler(state, operator)
        program = compiler.compile()
        out.svd_count = sum(op['kind'] == 'svd' for op in program)
        out.reference_svd_tensor_bytes = sum(
            16*(m*n+m*min(m, n)+min(m, n)*n)
            for m, n in [compiler.shapes[op['inputs'][0]] for op in program if op['kind'] == 'svd'])
        initial = [core.Tensor.from_numpy(np.asarray(node.tensor, dtype=np.complex128), out.context)
                   for node in state.node_list+operator.node_list]
        initial.append(core.Tensor.from_numpy(np.ones((1, 1, 1), dtype=np.complex128), out.context))
        out.state = core.TtnsEngine(initial, len(state.node_list), len(compiler.shapes), compiler.persistent, program)
        if hasattr(out.state,'python_lanczos'):
            out.state.python_lanczos=policy=="python-svd-v2"
        elif policy=="python-svd-v2":
            raise RuntimeError("Rebuild the native engine with dynamic reference Lanczos")
        if hasattr(out.state, 'reuse_workspace'):
            out.state.reuse_workspace = bool(reuse_workspace)
        out.instruction_count = len(program)
        out.planned_instruction_count = compiler.planned_count
        out.plan_cache_info = _plan.cache_info()._asdict()
        return out

    def step(self, dt):
        if np.iscomplexobj(dt):
            raise NotImplementedError("native TTNS currently requires a real timestep")
        if not np.isfinite(dt) or dt == 0:
            raise ValueError("native TTNS needs a finite nonzero timestep")
        with self._lock:
            self.state.step(float(dt))

    def to_python(self):
        with self._lock:
            state = self._template.metacopy()
            for qn, node, tensor in zip(self._qns, state.node_list, self.state.export_sites()):
                node.tensor = tensor.to_numpy()
                node.qn = qn.copy()
            if self.state.steps:
                from scipy import stats
                count = 2*(2*len(state.node_list)-1)
                state.evolve_config.stat = stats.describe(self.trace[-count:, 2])
            return state

    @property
    def trace(self):
        with self._lock:
            return np.asarray(self.state.trace, dtype=np.int32).reshape(-1, 4)

    def populations(self, node, physical_axis=0):
        """Physical-basis populations from the resident root-canonical state.

        Contract the reduced density along the root-to-target path. Off-path
        isometries cancel exactly in the canonical representation maintained by
        the sweep. Only the small physical density matrix crosses to the CPU;
        no normalization, clipping or state mutation is performed.
        """
        with self._lock:
            if not hasattr(self.state, 'observe'):
                raise RuntimeError('Rebuild the native engine with resident observations')
            if not 0 <= node < len(self._site_shapes):
                raise IndexError('TTNS node index')
            nphysical = len(self._site_shapes[node])-len(self._children[node])-1
            if not 0 <= physical_axis < nphysical:
                raise IndexError('physical axis index')
            key = node, physical_axis
            if key not in self._observation_plans:
                compiler = _Compiler.__new__(_Compiler)
                compiler.shapes = list(self._site_shapes)+[(1,1)]
                compiler.code = []
                path = [node]
                while self._parents[path[-1]] >= 0:
                    path.append(self._parents[path[-1]])
                path.reverse()
                env = len(self._site_shapes)
                for position, inode in enumerate(path):
                    rank = len(self._site_shapes[inode])
                    axis = (len(self._children[inode])+physical_axis if inode == node else
                            self._children[inode].index(path[position+1]))
                    ket = list(range(rank))
                    bra = list(ket)
                    bra[-1] = rank
                    bra[axis] = rank+1
                    env = compiler.contraction([inode, compiler.conjugate(inode), env],
                                               [ket, bra, [ket[-1], bra[-1]]],
                                               [ket[axis], bra[axis]])
                self._observation_plans[key] = (len(compiler.shapes), compiler.code, env)
            count, program, output = self._observation_plans[key]
            density = self.state.observe(count, program, output).to_numpy()
            return np.diag(density).real.copy()*abs(self._coeff)**2
