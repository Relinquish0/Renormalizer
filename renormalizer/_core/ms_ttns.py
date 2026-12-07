"""Optional resident fixed-rank Multiset TTNS sweep; the Python API is retained.

Each Hamiltonian block binds the bra/ket component environments independently.
Only the local coefficient bank is flattened across sets for the shared Lanczos
solve. No population freezing, rank adaptation or inter-set coherence is dropped.
"""
import copy
import threading
import numpy as np

from .engine import require
from .ttns import _Compiler


def available():
    try:
        return hasattr(require().TtnsEngine, 'root_populations')
    except (RuntimeError, AttributeError):
        return False


class _MsCompiler(_Compiler):
    def __init__(self, state, operator, simplify_identity=True):
        self.state, self.operator = state, operator
        self.nodes = state.node_list
        self.nn, self.nset = len(self.nodes), state.nset
        self.n = self.nn*self.nset
        self.shapes = [tuple(c.node_list[i].shape) for i in range(self.nn) for c in state.ttns_list]
        self.identities={}
        if simplify_identity:
            for pair,(a,b) in enumerate(operator.active_pairs_index):
                if a==b: continue
                coefficients=[]
                for i,w in enumerate(operator.pair_node_tensors[pair]):
                    nc=len(self.nodes[i].children);shape=w.shape
                    if len(shape)!=nc+3 or any(x!=1 for x in shape[:nc]+shape[-1:]):break
                    matrix=np.asarray(w).reshape(shape[nc],shape[nc+1])
                    coefficient=matrix[0,0]
                    if matrix.shape[0]!=matrix.shape[1] or not np.array_equal(matrix,coefficient*np.eye(matrix.shape[0])):break
                    coefficients.append(coefficient)
                if len(coefficients)==self.nn:self.identities[pair]=coefficients
        self.operator_data=[np.asarray(self.identities[pair][i]) if pair in self.identities else w
                            for pair,values in enumerate(operator.pair_node_tensors) for i,w in enumerate(values)]
        self.shapes += [tuple(w.shape) for w in self.operator_data]
        self.identity = len(self.shapes)
        self.shapes.append((1,1,1))
        self.identity2=self.add((1,1))
        self.up, self.down = {}, {}
        for pair in range(len(operator.active_pairs_index)):
            self.down[pair,0] = self.identity2 if pair in self.identities else self.identity
            if pair not in self.identities and self.shapes[self.w(pair,0)][-1] != 1:
                raise NotImplementedError('Multiset operator root bond must be one')
            for i in range(1,self.nn):
                rank = self.shapes[self.site(i,0)][-1]
                shape = (rank,rank) if pair in self.identities else (rank,self.shapes[self.w(pair,i)][-1],rank)
                self.up[pair,i], self.down[pair,i] = self.add(shape), self.add(shape)
        self.persistent = len(self.shapes)
        self.code = []
        self.transform(self.identity,shape=(1,1),dest=self.identity2)

    def site(self, node, iset):
        return node*self.nset+iset

    def w(self, pair, node):
        return self.n+pair*self.nn+node

    def labels(self, node):
        nc = len(self.nodes[node].children)
        rank = len(self.shapes[self.site(node,0)])
        npb = rank-nc-1
        bra = [('b',i) for i in range(nc)]+[('p',i,'u') for i in range(npb)]+[('b','parent')]
        ket = [('k',i) for i in range(nc)]+[('p',i,'d') for i in range(npb)]+[('k','parent')]
        op = [('w',i) for i in range(nc)]+[('p',i,d) for i in range(npb) for d in ['u','d']]+[('w','parent')]
        return bra,ket,op

    def environment(self, node, child_axis=None):
        if node==0 and child_axis is None:
            return
        conjugates = {a:self.conjugate(self.site(node,a)) for a in range(self.nset)}
        for pair,(alpha,beta) in enumerate(self.operator.active_pairs_index):
            bra,ket,wl = self.labels(node)
            identity=pair in self.identities
            if identity:
                nc=len(self.nodes[node].children);bra[nc:-1]=ket[nc:-1]
            inputs, labels = [], []
            for axis,child in enumerate(self.nodes[node].children):
                if axis==child_axis: continue
                inode = self.state.node_idx[child]
                inputs.append(self.up[pair,inode]); labels.append([bra[axis],ket[axis]] if identity else [bra[axis],wl[axis],ket[axis]])
            if child_axis is not None:
                inputs.append(self.down[pair,node]); labels.append([bra[-1],ket[-1]] if identity else [bra[-1],wl[-1],ket[-1]])
            inputs += [conjugates[alpha],self.site(node,beta)];labels += [bra,ket]
            if not identity:inputs.append(self.w(pair,node));labels.append(wl)
            elif self.identities[pair][node]!=1:inputs.append(self.w(pair,node));labels.append([])
            if child_axis is None:
                dest = self.up[pair,node]; output = [bra[-1],ket[-1]] if identity else [bra[-1],wl[-1],ket[-1]]
            else:
                child = self.state.node_idx[self.nodes[node].children[child_axis]]
                dest = self.down[pair,child]; output = [bra[child_axis],ket[child_axis]] if identity else [bra[child_axis],wl[child_axis],ket[child_axis]]
            self.contraction(inputs,labels,output,dest)

    def coupled(self, node, matrices=None):
        sites = [self.site(node,i) for i in range(self.nset)] if matrices is None else matrices
        terms = []
        # Follow the reference grouping order for accumulation of Hamiltonian pairs.
        order = [p for group in self.operator.node_groups[node] for p in group['pair_ids']]
        for pair in order:
            alpha,beta = self.operator.active_pairs_index[pair]
            identity=pair in self.identities
            if matrices is None:
                bra,ket,wl = self.labels(node)
                if identity:
                    nc=len(self.nodes[node].children);bra[nc:-1]=ket[nc:-1]
                inputs,labels = [],[]
                for axis,child in enumerate(self.nodes[node].children):
                    inputs.append(self.up[pair,self.state.node_idx[child]])
                    labels.append([bra[axis],ket[axis]] if identity else [bra[axis],wl[axis],ket[axis]])
                inputs.append(self.down[pair,node]);labels.append([bra[-1],ket[-1]] if identity else [bra[-1],wl[-1],ket[-1]])
                if not identity:inputs.append(self.w(pair,node));labels.append(wl)
                elif self.identities[pair][node]!=1:inputs.append(self.w(pair,node));labels.append([])
                inputs.append(sites[beta]);labels.append(ket)
                output = bra
            else:
                inputs = [self.up[pair,node],self.down[pair,node],sites[beta]]
                labels = [[0,2],[3,4],[2,4]] if identity else [[0,1,2],[3,1,4],[2,4]]
                output = [0,3]
            self.contraction(inputs,labels,output)
            instruction = self.code.pop()
            terms.append(dict(target=alpha,source=beta,inputs=inputs,plan=instruction['plan']))
        used = list(dict.fromkeys(sites+[r for t in terms for r in t['inputs']]))
        self.code.append(dict(kind='coupled',inputs=used,outputs=sites,terms=terms,
                              node=node,sign=1 if matrices is None else -1))

    def merge_parent(self, child, matrices):
        parent = self.state.node_idx[self.nodes[child].parent]
        axis = self.nodes[child].idx_as_child
        for a,value in enumerate(matrices):
            source = self.site(parent,a); labels = list(range(len(self.shapes[source])))
            new = len(labels); output = labels.copy(); output[axis] = new
            self.contraction([source,value],[labels,[labels[axis],new]],output,source)

    def merge_child(self, parent, axis, matrices):
        child = self.state.node_idx[self.nodes[parent].children[axis]]
        for a,value in enumerate(matrices):
            source = self.site(child,a); labels = list(range(len(self.shapes[source])))
            new = len(labels); output = labels[:-1]+[new]
            self.contraction([source,value],[labels,[labels[-1],new]],output,source)

    def split_sets(self, node, axis):
        inputs=[];outputs=[];descriptors=[]
        for a in range(self.nset):
            source=self.site(node,a);shape=self.shapes[source]
            perm=[i for i in range(len(shape)) if i!=axis]+[axis]
            moved=tuple(shape[i] for i in perm);m,n=int(np.prod(moved[:-1])),moved[-1]
            if m<n:raise NotImplementedError('native Multiset needs sanitised fixed ranks')
            inputs.append(self.transform(source,perm,(m,n)))
            u,r=self.add((m,n)),self.add((n,n));outputs.extend([u,r])
            descriptors.append((source,perm,moved,u,r))
        self.code.append(dict(kind='svd_many',inputs=inputs,outputs=outputs))
        for source,perm,moved,u,r in descriptors:
            shaped=self.transform(u,shape=moved)
            self.transform(shaped,[perm.index(i) for i in range(len(perm))],dest=source)
        return [item[-1] for item in descriptors]

    def transposed(self, values):
        return [self.transform(v,[1,0]) for v in values]

    def forward(self, node):
        for axis,child in enumerate(self.nodes[node].children):
            self.merge_child(node,axis,self.transposed(self.split_sets(node,axis)))
            self.environment(node,axis)
            self.forward(self.state.node_idx[child])
        self.coupled(node)
        if node:
            matrices = self.split_sets(node,len(self.shapes[self.site(node,0)])-1)
            self.environment(node)
            self.coupled(node,matrices)
            self.merge_parent(node,self.transposed(matrices))

    def backward(self, node):
        self.coupled(node)
        for axis in reversed(range(len(self.nodes[node].children))):
            child = self.state.node_idx[self.nodes[node].children[axis]]
            matrices = self.transposed(self.split_sets(node,axis))
            self.environment(node,axis)
            self.coupled(child,matrices)
            self.merge_child(node,axis,matrices)
            self.backward(child)
            values = self.split_sets(child,len(self.shapes[self.site(child,0)])-1)
            self.merge_parent(child,self.transposed(values))
            self.environment(child)

    def compile(self):
        for node in self.state.postorder_list(): self.environment(self.state.node_idx[node])
        for i,node in enumerate(self.nodes):
            for axis in range(len(node.children)): self.environment(i,axis)
        self.forward(0); self.backward(0)
        live = set(range(self.n)); kept = []
        self.planned_count = len(self.code)
        for instruction in reversed(self.code):
            if instruction['kind'] in ['svd','svd_many','coupled'] or live.intersection(instruction['outputs']):
                kept.append(instruction); live.difference_update(instruction['outputs']); live.update(instruction['inputs'])
        self.code = list(reversed(kept))
        return self.code

    def register_sets(self):
        """Logical ownership, independent of the physical CUDA ordinals."""
        owners=[-1]*len(self.shapes)
        for i in range(self.n):owners[i]=i%self.nset
        for pair,(alpha,beta) in enumerate(self.operator.active_pairs_index):
            for node in range(self.nn):owners[self.w(pair,node)]=alpha
            for node in range(1,self.nn):
                owners[self.up[pair,node]]=owners[self.down[pair,node]]=alpha
        owners[self.identity]=owners[self.identity2]=0
        for op in self.code:
            if op['kind'] in ('svd_many','qr_many'):
                for i,source in enumerate(op['inputs']):
                    owners[op['outputs'][2*i]]=owners[op['outputs'][2*i+1]]=owners[source]
            elif op['kind']!='coupled':
                for dest in op['outputs']:
                    if owners[dest]<0:owners[dest]=owners[op['inputs'][0]]
            assert all(owners[i]>=0 for i in op['inputs']+op['outputs'])
        return [max(0,owner) for owner in owners]


class _ContextGroup:
    def __init__(self,contexts):self.contexts=contexts
    @property
    def stats(self):
        values=[c.stats for c in self.contexts]
        return {key:sum(v[key] for v in values) for key in values[0]}


class NativeMsTtns:
    """Resident compatible-layout, zero-QN, fixed-SVD Multiset single-site TDVP.

    Normal MsTTNS.evolve remains available as the Python fallback. This explicit
    policy does not implement adaptive ranks, set freezing or imaginary time.
    """
    @classmethod
    def from_python(cls, state, operator, device=0, *, policy='python-ms-svd-v2', cache_bytes=2*1024**3,
                    reuse_workspace=True, strided_gemm=True, simplify_identity=True, batch_pairs=True,
                    svd_workers=4, krylov_cap=24, krylov_block_size=50, krylov_rtol=1e-8, krylov_atol=1e-10,
                    devices=None):
        from renormalizer.tn import MsTTNS, MsTTNO
        from renormalizer.utils import EvolveMethod
        if type(state) is not MsTTNS or type(operator) is not MsTTNO:
            raise TypeError('NativeMsTtns requires MsTTNS / MsTTNO')
        if policy not in ('python-ms-svd-v2','matched-ms-svd-v1'):
            raise NotImplementedError('unsupported fixed-SVD Multiset policy')
        if (krylov_block_size<1 or not np.isfinite(krylov_rtol) or not np.isfinite(krylov_atol)
                or krylov_rtol<0 or krylov_atol<0 or krylov_cap<1):
            raise ValueError('invalid Krylov workspace/tolerance settings')
        if state.evolve_config.method!=EvolveMethod.tdvp_ps or state.evolve_config.adaptive:
            raise NotImplementedError('native Multiset needs fixed-step single-site TDVP-PS')
        if state.nset!=operator.nset: raise ValueError('Multiset state/operator set count')
        state._require_common_layout(); state.check_canonical()
        parents=lambda tree:[-1 if n.parent is None else tree.node_idx[n.parent] for n in tree.node_list]
        if any(parents(op)!=parents(state) for op in operator.active_pair_ttnos):
            raise ValueError('Multiset state/operator topology differs')
        for component in state.ttns_list:
            if component.coeff!=1 or np.any(component.qntot) or any(np.any(n.qn) for n in component.node_list):
                raise NotImplementedError('native Multiset requires unit coefficients and zero QN')
        if state.coeff!=1 or any(np.any(b.sigmaqn) for bn in state.basis.node_list for b in bn.basis_sets):
            raise NotImplementedError('native Multiset requires unit coefficient and zero physical QN')
        arrays=[n.tensor for c in state.ttns_list for n in c.node_list]
        arrays += [w for pair in operator.pair_node_tensors for w in pair]
        if any(np.asarray(a).dtype not in (np.dtype('float64'),np.dtype('complex128')) for a in arrays):
            raise TypeError('native Multiset requires float64 / complex128')
        if cache_bytes<0: raise ValueError('cache_bytes must be nonnegative')
        if svd_workers<1: raise ValueError('svd_workers must be positive')
        core = require()
        if not hasattr(core.TtnsEngine,'root_populations'):
            raise RuntimeError('Rebuild the C++ engine with resident Multiset support')
        if policy=='python-ms-svd-v2' and not hasattr(core.TtnsEngine,'python_lanczos'):
            raise RuntimeError('Rebuild the C++ engine with dynamic reference Lanczos')
        out=cls();out._lock=threading.RLock();out.nset=state.nset;out.nn=len(state.node_list)
        if devices is None:placement=[int(device)]*state.nset
        else:
            pool=list(map(int,devices))
            if not pool:raise ValueError('empty device placement')
            if len(pool)==state.nset:placement=pool
            elif len(set(pool))==len(pool) and len(pool)<=state.nset:
                placement=[pool[min(i*len(pool)//state.nset,len(pool)-1)] for i in range(state.nset)]
            else:raise ValueError('devices must be a unique GPU pool or one ordinal per electronic set')
        unique=list(dict.fromkeys(placement));rank={d:i for i,d in enumerate(unique)}
        if len(unique)>1 and any(d<0 for d in unique):
            raise NotImplementedError('sharded sweep requires CUDA devices; use Python for mixed placement')
        if len(unique)>1 and not hasattr(core,'ShardedTtnsEngine'):
            raise RuntimeError('Rebuild the native engine with set-sharded sweep support')
        out.contexts=[core.Context(d) for d in unique];out.placement=tuple(placement)
        for context in out.contexts:
            context.set_cache_limit(int(cache_bytes));context.strided_gemm=bool(strided_gemm)
        out.context=out.contexts[0] if len(unique)==1 else _ContextGroup(out.contexts)
        out._templates=[c.metacopy() for c in state.ttns_list]
        out._config=copy.deepcopy(state.evolve_config)
        out._compress=copy.deepcopy(state.compress_config)
        out._qns=[[n.qn.copy() for n in c.node_list] for c in state.ttns_list]
        compiler=_MsCompiler(state,operator,simplify_identity=simplify_identity);program=compiler.compile()
        source=[c.node_list[i].tensor for i in range(out.nn) for c in state.ttns_list]
        source += compiler.operator_data
        source.append(np.ones((1,1,1),dtype=complex))
        owners=compiler.register_sets()
        owner_ranks=[rank[placement[a]] for a in owners]
        initial=[core.Tensor.from_numpy(np.asarray(x,dtype=np.complex128),out.contexts[owner_ranks[i]])
                 for i,x in enumerate(source)]
        if len(unique)==1:
            out.state=core.TtnsEngine(initial,compiler.n,len(compiler.shapes),compiler.persistent,program)
        else:
            out.state=core.ShardedTtnsEngine(initial,compiler.n,len(compiler.shapes),compiler.persistent,program,
                out.contexts,[rank[d] for d in placement],owner_ranks)
        out.state.reuse_workspace=bool(reuse_workspace);out.state.krylov_cap=int(krylov_cap)
        if hasattr(out.state,'python_lanczos'):
            # The old policy spelling remains an API alias, not an escape
            # hatch back to the removed capped solver.
            out.state.python_lanczos=True
            out.state.krylov_block_size=int(krylov_block_size)
            out.state.krylov_rtol=float(krylov_rtol);out.state.krylov_atol=float(krylov_atol)
        out.state.batch_pairs=bool(batch_pairs)
        out.state.svd_workers=int(svd_workers)
        out.instruction_count=len(program);out.planned_instruction_count=compiler.planned_count
        out.svd_count=sum(len(i['inputs']) if i['kind']=='svd_many' else i['kind']=='svd' for i in program)
        out.identity_pairs=len(compiler.identities)
        return out

    def step(self, dt):
        if np.iscomplexobj(dt): raise NotImplementedError('native Multiset requires real timesteps')
        with self._lock: self.state.step(float(dt))

    def populations(self):
        with self._lock: return self.state.root_populations(self.nset).to_numpy()

    @property
    def trace(self):
        with self._lock: return np.asarray(self.state.trace,dtype=np.int32).reshape(-1,4)

    def to_python(self):
        from renormalizer.tn import MsTTNS
        with self._lock:
            values=self.state.export_sites()
            components=[t.metacopy() for t in self._templates]
            for a,c in enumerate(components):
                for i,node in enumerate(c.node_list):
                    node.tensor=values[i*self.nset+a].to_numpy();node.qn=self._qns[a][i].copy()
            result=MsTTNS(components[0].basis,ttns_list=components,_copy_components=False)
            result.evolve_config=copy.deepcopy(self._config)
            result.compress_config=copy.deepcopy(self._compress)
            return result
