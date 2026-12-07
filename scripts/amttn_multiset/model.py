"""AMTTN v1 Holstein g=4 case with a neutral frozen Multiset interchange.

Reference: arXiv:2611.28181v1, III.A / Appendix D. The author's pinned AMTTN
example supplies the order-4 Krylov initialisation and MPS-tree capacity.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

# J is the signed coefficient in H: the paper's positive J=omega0=1
# appears with an explicit minus sign in Eq. (31).
N=25; D=128; G=4.; J=-1.; DT=.05; STEPS=100; CAP=24

def config(chi,n=N,d=D):
    return argparse.Namespace(N=n,nbose=d,g=G,J=J,chi=chi,dt=DT,tmax=5.,fixed=True,cuda=False)

def physical_substeps(step):
    if step!=1:return [DT]
    endpoints=np.logspace(np.log10(DT)-5,np.log10(DT),10)
    return np.diff(np.r_[0.,endpoints]).tolist()

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()

def freeze(root,chi,n=N,d=D):
    import paper_holstein
    from paper_holstein import hamiltonian,initial_state
    args=config(chi,n,d)
    sysinf,H=hamiltonian(args)
    state,_=initial_state(args,sysinf,H)
    folder=Path(root)/('initial-n%d-d%d-chi%d'%(n,d,chi));folder.mkdir(parents=True,exist_ok=True)
    edges=state.bond_dimensions();nn=state.ntensors()
    parents=[-1]*nn;ranks=[1]*nn
    for (child,parent),values in edges.items():
        values=np.asarray(values);assert np.all(values==values.ravel()[0])
        parents[child]=parent;ranks[child]=int(values.ravel()[0])
    children=[[j for j,p in enumerate(parents) if p==i] for i in range(nn)]
    nodes=[]
    for i in range(nn):
        shape=([ranks[j] for j in children[i]] if children[i] else [d])+[ranks[i]]
        # site_tensor(i) addresses a physical leaf, whereas [i] addresses the
        # complete tree node (and returns copies of its per-set node data).
        matrices=state[i]
        bank=np.stack([np.array(m.as_matrix()).reshape(shape) for m in matrices])
        if i:
            matrix=bank.reshape(n,-1,shape[-1])
            gram=matrix.conj().swapaxes(1,2)@matrix
            np.testing.assert_allclose(gram,np.broadcast_to(np.eye(shape[-1]),gram.shape),atol=1e-10,rtol=1e-10)
        file=folder/('node_%d.npz'%i);np.savez_compressed(file,tensor=bank)
        nodes.append(dict(id=i,parent=parents[i],children=children[i],shape=shape,sha256=digest(file)))
    # Public mutable node access invalidates the centre metadata even though
    # only copies were read. Every non-root isometry has just been checked.
    state.force_set_orthogonality_centre(0)
    populations=np.real(state.set_weights())
    np.testing.assert_allclose(populations,np.eye(n)[n//2],atol=1e-12)
    # Independent overlap with the known phonon vacuum: populations alone would
    # not detect an accidental change of the bath state during initialisation.
    import opt_einsum as oe
    env={}
    for item in reversed(nodes):
        with np.load(folder/('node_%d.npz'%item['id'])) as data:bank=data['tensor']
        if not item['children']:
            env[item['id']]=bank[:,0,:]
        else:
            labels=list(range(bank.ndim));args=[bank,labels]
            for axis,child in enumerate(item['children']):args.extend([env.pop(child),[0,axis+1]])
            args.append([0,bank.ndim-1]);env[item['id']]=oe.contract(*args,optimize='optimal')
    vacuum=env[0].ravel()
    np.testing.assert_allclose(vacuum,np.eye(n)[n//2],atol=1e-11)
    report=dict(N=n,D=d,g=G,J=J,chi=chi,dt=DT,steps=STEPS,nodes=nodes,
                author_source_commit='72dc190cf82184d0cde2f8928c866d495e606465',
                author_example_sha256=digest(paper_holstein.__file__),
                topology='ntreeBuilder.mps_tree(dims, chi, lhd=min(chi,D))',
                initialisation='order-4 Krylov initial SPFs, pad_to fixed capacity; physical vacuum unchanged',
                population=np.asarray(populations).tolist(),vacuum_overlap_real=vacuum.real.tolist(),
                vacuum_overlap_imag=vacuum.imag.tolist())
    (folder/'metadata.json').write_text(json.dumps(report,indent=2))
    return folder

def load_spec(folder):
    folder=Path(folder);spec=json.loads((folder/'metadata.json').read_text())
    for node in spec['nodes']:assert digest(folder/('node_%d.npz'%node['id']))==node['sha256']
    return spec

def build_reno(folder,spec,owned_sets=None):
    from renormalizer import BasisSHO,Op
    from renormalizer.model.basis import BasisDummy
    from renormalizer.tn import BasisTree,TreeNodeBasis,TreeNodeTensor,TTNS,MsTTNS,MsTTNO
    from renormalizer.tn.node import copy_connection
    from renormalizer.utils import EvolveConfig,EvolveMethod,CompressConfig,CompressCriteria
    n=spec['N'];bases=[BasisSHO(('v',i),1.,spec['D']) for i in range(n)]
    bnodes=[];leaf=0
    for item in spec['nodes']:
        basis=BasisDummy(('internal',item['id'])) if item['children'] else bases[leaf]
        if not item['children']:leaf+=1
        bnode=TreeNodeBasis([basis]);bnodes.append(bnode)
        if item['parent']>=0:bnodes[item['parent']].add_child(bnode)
    assert leaf==n
    tree=BasisTree(bnodes[0]);assert tree.node_list==bnodes
    banks=[[] for _ in range(n)]
    for item in spec['nodes']:
        with np.load(Path(folder)/('node_%d.npz'%item['id'])) as data:bank=data['tensor']
        if item['children']:bank=np.expand_dims(bank,-2)
        for a in range(n):
            array=bank[a]
            if owned_sets is not None:
                if a in owned_sets:
                    # A view of bank[a] would keep every non-owned row of the
                    # decompressed bank alive for the entire Python import.
                    array=np.array(array,copy=True)
                else:
                    # Non-owned rows provide shape/QN metadata only.
                    array=np.broadcast_to(np.array(0j),array.shape)
            banks[a].append(TreeNodeTensor(array,np.zeros((array.shape[-1],1),int)))
    components=[]
    for a,nodes in enumerate(banks):
        comp=TTNS(tree,root=copy_connection(bnodes,nodes))
        if owned_sets is None or a in owned_sets:comp.check_canonical()
        components.append(comp)
    state=MsTTNS(tree,ttns_list=components,_copy_components=False)
    state.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps,adaptive=False)
    state.compress_config=CompressConfig(CompressCriteria.fixed,max_bonddim=spec['chi'])
    blocks=[[None]*n for _ in range(n)]
    numbers=[Op(r'b^\dagger b',('v',i)) for i in range(n)]
    for i in range(n):
        blocks[i][i]=numbers+[Op(r'b^\dagger + b',('v',i),spec['g'])]
        if i+1<n:blocks[i][i+1]=blocks[i+1][i]=Op('I',('v',0),spec['J'])
    operator=MsTTNO(tree,blocks,nset=n)
    return state,operator

def build_pyttn(folder,spec,backend='cuda'):
    import pyttn as p
    if backend=='cuda':
        from pyttn.ttnpp.cuda.linalg import backend as cuda_backend
        cuda_backend.initialise(0,1)
        import cupy as cp
        if int(cp.cuda.Device(0).compute_capability)<80:
            # The upstream FP64 grouped tile kernel deliberately traps below
            # sm80. Use its public, full-precision cuBLAS routing on Volta.
            p.ttnpp.cuda.set_grouped_gemm_limits(max_work=0)
    from paper_holstein import hamiltonian
    args=config(spec['chi'],spec['N'],spec['D']);sysinf,H=hamiltonian(args)
    tree=p.ntreeBuilder.mps_tree(sysinf.mode_dimensions(),args.chi,lhd=min(args.chi,args.nbose))
    state=p.ms_ttn(args.N,tree,dtype=np.complex128,backend=backend)
    state.decomposition_mode=p.ttnpp.decomposition_mode.gesvd
    for item in spec['nodes']:
        with np.load(Path(folder)/('node_%d.npz'%item['id'])) as data:bank=data['tensor']
        copies=state[item['id']]
        for node,v in zip(copies,bank):node.set_matrix(np.ascontiguousarray(v.reshape(-1,item['shape'][-1])))
        state[item['id']]=copies
        if backend=='cuda':__import__('cupy').cuda.runtime.deviceSynchronize()
    # The imported tensors were independently verified root-canonical before
    # freezing; restore that metadata after the public node setters invalidate it.
    state.force_set_orthogonality_centre(0)
    # Check the actual imported tensors before constructing the operator or
    # propagation caches. Mutable public node reads invalidate centre metadata.
    from pyttn.linalg import Matrix
    for item in spec['nodes']:
        with np.load(Path(folder)/('node_%d.npz'%item['id'])) as data:bank=data['tensor']
        for a,node in enumerate(state[item['id']]):
            actual=np.array(Matrix(node.as_matrix(),backend='blas'),copy=True).reshape(item['shape'])
            np.testing.assert_array_equal(actual,bank[a])
    state.force_set_orthogonality_centre(0)
    operator=p.ms_sop_operator(H,state,sysinf)
    sweep=p.tdvp(state,operator,expansion='onesite',krylov_dim=CAP,num_threads=1,set_var_num_threads=1,nstep=1)
    sweep.coefficient=-1j;sweep.expmv_tol=1e-10;sweep.dt=DT
    # Match the complete original sweep instead of silently skipping exact,
    # saturated subtrees (notably every leaf at chi=D=128).
    sweep.freeze_saturated_nodes=False
    return state,operator,sweep

def export_state(folder,state,spec,mode):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if mode=='pyttn':
        from pyttn.linalg import Matrix
        for item in spec['nodes']:
            matrices=state[item['id']]
            arrays=[np.array(Matrix(m.as_matrix(),backend='blas'),copy=True).reshape(item['shape']) for m in matrices]
            bank=np.stack(arrays)
            if item['children']:bank=np.expand_dims(bank,-2)
            np.save(folder/('node_%d.npy'%item['id']),bank)
    else:
        for item in spec['nodes']:
            np.save(folder/('node_%d.npy'%item['id']),np.stack([c.node_list[item['id']].tensor for c in state.ttns_list]))
