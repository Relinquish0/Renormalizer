"""Paper MPS sweep: QR, right-to-left then left-to-right, host MPI storage.

The compiler consumes a small shape protocol so the archived Python MPS
implementation can remain the reference namespace. No reference class or
Python numerical callback is retained by the native sweep.
"""
import gc,pickle,threading
from time import perf_counter
import numpy as np
from .ms_ttns import _MsCompiler
from .engine import require
from .mpi_ttns import initialize

class _MpsCompiler(_MsCompiler):
    def register_sets(self):
        # Import-time compatibility with older Python compiler facades.
        qr=[op for op in self.code if op['kind']=='qr_many']
        for op in qr:op['kind']='svd_many'
        try:return super().register_sets()
        finally:
            for op in qr:op['kind']='qr_many'

    def split_sets(self,node,axis):
        begin=len(self.code);result=super().split_sets(node,axis)
        for op in self.code[begin:]:
            if op['kind']=='svd_many':op['kind']='qr_many'
        return result

    def coupled(self,node,matrices=None):
        if matrices is None or not hasattr(self.operator,'bond_groups'):
            return super().coupled(node,matrices)
        saved=self.operator.node_groups[node]
        self.operator.node_groups[node]=self.operator.bond_groups[node]
        try:return super().coupled(node,matrices)
        finally:self.operator.node_groups[node]=saved

    def compile(self):
        if any(len(node.children)>1 for node in self.nodes):raise ValueError('MPS requires a chain')
        # Root is the last physical site, matching a left-canonical MPS.
        for node in self.state.postorder_list():self.environment(self.state.node_idx[node])
        self.code.append(dict(kind='begin_sweep',inputs=[self.identity2],outputs=[self.identity2]))
        for node in range(self.nn):
            self.coupled(node)
            if node+1<self.nn:
                r=self.transposed(self.split_sets(node,0))
                self.environment(node,0);self.coupled(node+1,r);self.merge_child(node,0,r)
        for node in reversed(range(self.nn)):
            self.coupled(node)
            if node:
                r=self.split_sets(node,len(self.shapes[self.site(node,0)])-1)
                self.environment(node);self.coupled(node,r);self.merge_parent(node,self.transposed(r))
        live=set(range(self.n));kept=[];self.planned_count=len(self.code)
        for op in reversed(self.code):
            if op['kind'] in ['qr_many','coupled','begin_sweep'] or live.intersection(op['outputs']):
                kept.append(op);live.difference_update(op['outputs']);live.update(op['inputs'])
        self.code=list(reversed(kept))
        # Drop the unused per-term output slots generated during contraction
        # planning. Keep the immutable and environment prefix stable.
        used=set(range(self.persistent))
        for op in self.code:used.update(op['inputs']);used.update(op['outputs'])
        mapping={old:new for new,old in enumerate(sorted(used))}
        self.shapes=[self.shapes[i] for i in sorted(used)]
        for op in self.code:
            op['inputs']=[mapping[i] for i in op['inputs']];op['outputs']=[mapping[i] for i in op['outputs']]
            for term in op.get('terms',[]):term['inputs']=[mapping[i] for i in term['inputs']]
        return self.code

class _Node:
    def __init__(self):self.parent=None;self.children=[]
    @property
    def idx_as_child(self):return 0

class _Tensor:
    def __init__(self,value):self.tensor=value
    @property
    def shape(self):return self.tensor.shape

class _Protocol:pass

def _protocol(ms_mps,model,comm,placement):
    rank=comm.Get_rank();n=int(ms_mps.N_electron);owned=[a for a in range(n) if placement[a]==rank]
    ref=ms_mps.msmps[owned[0]];nn=len(ref)
    profile=[tuple(t.shape) for t in ref]
    if ref.to_right or ref.qnidx!=nn-1:raise ValueError('Reference must be left canonical at the last physical site')
    if any(p!=profile for p in comm.allgather(profile)):raise ValueError('MPS row shapes differ across ranks')
    nodes=[_Node() for _ in range(nn)]
    for i in range(nn-1):nodes[i].children=[nodes[i+1]];nodes[i+1].parent=nodes[i]
    state=_Protocol();state.node_list=nodes;state.node_idx={v:i for i,v in enumerate(nodes)};state.nset=n
    state.postorder_list=lambda:list(reversed(nodes));state.ttns_list=[]
    for a in range(n):
        component=_Protocol();component.node_list=[]
        row=ms_mps.msmps[a] if a in owned else None
        if row is not None and (row.coeff!=1 or np.any(row.qntot) or any(np.any(q) for q in row.qn)):
            raise NotImplementedError('Paper bridge requires unit row coefficients and zero QN')
        for inode in range(nn):
            site=nn-1-inode;shape=profile[site]
            array=np.asarray(row[site].array) if row is not None else np.broadcast_to(np.array(0j),shape)
            if array.dtype not in (np.dtype('float64'),np.dtype('complex128')):raise TypeError('FP64 MPS required')
            if site==0:
                if shape[0]!=1:raise ValueError('Nonunit MPS left boundary')
                array=array.reshape(shape[1:])
            component.node_list.append(_Tensor(array))
        state.ttns_list.append(component)
    local_pairs=list(map(tuple,model._active_pairs_index))
    pairs=sorted(set(p for rows in comm.allgather(local_pairs) for p in rows));lookup={p:i for i,p in enumerate(pairs)}
    local={p:i for i,p in enumerate(local_pairs)}
    descriptors={}
    for pair,j in local.items():
        if placement[pair[0]]!=rank:continue
        mpo=model._active_pair_mpos[j]
        if getattr(mpo,'coeff',1)!=1:raise NotImplementedError('Nonunit MPO coefficient')
        shapes=[];coefficients=[]
        for site in range(nn):
            w=np.asarray(mpo[site].array);shapes.append(tuple(w.shape))
            if pair[0]!=pair[1]:
                if w.shape[0]!=1 or w.shape[-1]!=1:raise NotImplementedError('Paper off-diagonal blocks must be identities')
                matrix=w.reshape(w.shape[1:3]);c=matrix[0,0]
                if not np.array_equal(matrix,c*np.eye(matrix.shape[0])):raise NotImplementedError('Nonidentity electronic coupling')
                coefficients.append(complex(c))
        descriptors[pair]=(shapes,coefficients)
    global_descriptors={p:d for part in comm.allgather(descriptors) for p,d in part.items()}
    operator=_Protocol();operator.active_pairs_index=pairs;operator.pair_node_tensors=[]
    for pair in pairs:
        values=[];shapes,coefficients=global_descriptors[pair]
        for inode in range(nn):
            site=nn-1-inode;shape=shapes[site]
            if pair[0]!=pair[1]:
                w=(coefficients[site]*np.eye(shape[1],dtype=complex)).reshape(shape)
            elif placement[pair[0]]==rank:w=np.asarray(model._active_pair_mpos[local[pair]][site].array)
            else:w=np.broadcast_to(np.array(0j),shape)
            if site==0:w=w.reshape(w.shape[1:])
            values.append(w)
        operator.pair_node_tensors.append(values)
    local_order=[]
    for inode in range(nn):
        site=nn-1-inode
        local_order.append([[lookup[local_pairs[p]] for p in g['pair_ids'] if placement[local_pairs[p][0]]==rank]
                            for g in model._site_group_templates[site]])
    orders=comm.allgather(local_order);operator.node_groups=[];operator.bond_groups=[]
    for inode in range(nn):
        operator.node_groups.append([dict(pair_ids=g) for order in orders for g in order[inode] if g])
        groups=[]
        for r in range(comm.Get_size()):
            grouped={}
            for p,(a,b) in enumerate(pairs):
                if placement[a]==r:
                    channel=operator.pair_node_tensors[p][inode].shape[-1]
                    grouped.setdefault(channel,[]).append(p)
            groups.extend(dict(pair_ids=g) for g in grouped.values())
        operator.bond_groups.append(groups)
    return state,operator

class NativeMpiMps:
    @classmethod
    def from_reference(cls,ms_mps,model,comm,*,device=0,consume=False,cache_bytes=1024**3):
        started=perf_counter()
        core=require();rank,size=initialize();n=int(ms_mps.N_electron)
        core.mpi_agree_error('MPI world/row count mismatch' if n<size or comm.Get_rank()!=rank or comm.Get_size()!=size else '')
        counts=[n//size+(r<n%size) for r in range(size)];placement=[r for r,c in enumerate(counts) for _ in range(c)]
        state,operator=_protocol(ms_mps,model,comm,placement);nn=len(state.node_list)
        if consume:
            for a in range(n):
                if placement[a]!=rank:ms_mps.msmps[a]=None
        # Prefix construction is cheap and does not allocate full unowned rows.
        sources=[c.node_list[i].tensor for i in range(nn) for c in state.ttns_list]
        for pair,values in zip(operator.active_pairs_index,operator.pair_node_tensors):
            for w in values:sources.append(np.asarray(w).reshape(-1)[0] if pair[0]!=pair[1] else w)
        sources.append(np.ones((1,1,1),dtype=complex));immutable=len(sources)
        packet=b'';message=''
        try:
            if rank==0:
                compiler=_MpsCompiler(state,operator);program=compiler.compile()
                owners=[placement[a] for a in compiler.register_sets()]
                packet=pickle.dumps((compiler.shapes,program,owners,compiler.persistent),protocol=4)
                del compiler,program,owners;gc.collect()
        except Exception as error:message=repr(error)
        core.mpi_agree_error(message)
        shapes,program,owners,persistent=pickle.loads(core.mpi_broadcast_bytes(packet))
        host=core.Context(-1);host.set_cache_limit(64*1024**2)
        compute=core.Context(device);compute.set_cache_limit(cache_bytes);compute.strided_gemm=True
        compile_seconds=perf_counter()-started;import_started=perf_counter()
        ids=[];initial=[];message=''
        try:
            for a in range(n):
                if placement[a]!=rank:continue
                for i in range(nn):
                    id=i*n+a;initial.append(core.Tensor.from_numpy(np.asarray(sources[id],dtype=complex),host));ids.append(id)
                    if consume:sources[id]=None;state.ttns_list[a].node_list[i].tensor=None
                if consume:ms_mps.msmps[a]=None
            for id in range(nn*n,immutable):
                if owners[id]==rank:initial.append(core.Tensor.from_numpy(np.asarray(sources[id],dtype=complex),host));ids.append(id)
        except Exception as error:message=repr(error)
        core.mpi_agree_error(message)
        out=cls();out.rank=rank;out.size=size;out.nset=n;out.nn=nn;out.placement=tuple(placement)
        out.host_context=host;out.compute_context=compute;out._lock=threading.RLock()
        out.state=core.MpiHostTtnsEngine(initial,ids,shapes,nn*n,immutable,program,owners,placement,host,compute)
        out.state.cache_environments=True;out.state.persistent_env_end=persistent
        out.state.basis_chunk_size=24;out.state.transactional=not consume
        out.state.normalize_roots=True;out.state.hamiltonian_shift=float(model._energy_offset)
        out.compile_seconds=compile_seconds;out.precision_import_seconds=perf_counter()-import_started
        return out

    def step(self,dt):
        with self._lock:self.state.step(float(dt))
    def populations(self):
        with self._lock:return self.state.populations().to_numpy()
    @property
    def trace(self):return np.asarray(self.state.trace,dtype=np.int32).reshape(-1,4)
    def write_final(self,directory):
        """Stream one owned physical-site bank at a time, without a full-state copy."""
        from pathlib import Path
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        owned=[a for a in range(self.nset) if self.placement[a]==self.rank]
        for site in range(self.nn):
            inode=self.nn-1-site
            bank=np.stack([self.state.export_owned_site(inode*self.nset+a).to_numpy() for a in owned])
            if site==0:bank=bank[:,None,:,:]
            np.savez_compressed(directory/('site%04d.npz'%site),tensor=bank,owned=np.asarray(owned))
    def dense(self):
        values=self.state.export_sites()
        if self.rank:return None
        result=[]
        for a in range(self.nset):
            bank=[values[(self.nn-1-site)*self.nset+a].to_numpy() for site in range(self.nn)]
            value=bank[0]
            for tensor in bank[1:]:value=np.tensordot(value,tensor,axes=(-1,0))
            result.append(value.reshape(-1))
        return np.concatenate(result)
