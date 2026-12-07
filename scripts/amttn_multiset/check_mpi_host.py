"""Collective native sweep, dense physics, dynamic depth and rollback checks."""
import argparse,json,os
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from mpi_loader import load

p=argparse.ArgumentParser();p.add_argument('--engine',type=Path,required=True)
p.add_argument('--repo',type=Path,required=True);p.add_argument('--device',type=int,default=-1)
args=p.parse_args()
if args.device>=0:
    local=int(os.environ.get('OMPI_COMM_WORLD_LOCAL_RANK','0'))
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    os.environ['CUDA_VISIBLE_DEVICES']=devices[0 if len(devices)==1 else local];os.environ['RENO_GPU']='0'
core,facade=load(args.engine,args.repo);rank,size=facade.initialize()
assert size in (1,2,4)

def agree(work):
    message=''
    try:work()
    except Exception as error:message=repr(error)
    core.mpi_agree_error(message)

def exact_coupled(rollback=False,localized=False,nset=4):
    d=17;rng=np.random.default_rng(761)
    matrix=rng.normal(size=(nset*d,nset*d))+1j*rng.normal(size=(nset*d,nset*d))
    matrix=(matrix+matrix.conj().T)*3
    vector=rng.normal(size=nset*d)+1j*rng.normal(size=nset*d);vector/=np.linalg.norm(vector)
    if localized:
        keep=vector.reshape(nset,d)[nset//2].copy();vector[:]=0
        vector.reshape(nset,d)[nset//2]=keep;vector/=np.linalg.norm(vector)
    places=[a*size//nset for a in range(nset)]
    arrays=[v for v in vector.reshape(nset,d)];owners=places.copy();terms=[]
    for a in range(nset):
        for b in range(nset):
            opid=len(arrays);arrays.append(matrix[a*d:(a+1)*d,b*d:(b+1)*d]);owners.append(places[a])
            terms.append(dict(target=a,source=b,inputs=[opid,b],plan=[(0,1,[1],[0],[0])]))
    shapes=[a.shape for a in arrays];ids=[i for i,r in enumerate(owners) if r==rank]
    host=core.Context(-1);compute=core.Context(args.device);compute.set_cache_limit(32*1024**2)
    initial=[core.Tensor.from_numpy(arrays[i],host) for i in ids]
    instruction=dict(kind='coupled',inputs=list(range(len(arrays))),outputs=list(range(nset)),terms=terms,node=0,sign=1)
    program=[instruction]
    if rollback:program.append(dict(kind='transform',inputs=[0],outputs=[0],permutation=[99]))
    engine=core.MpiHostTtnsEngine(initial,ids,shapes,nset,len(arrays),program,owners,places,host,compute)
    if rollback:
        failed=False
        try:engine.step(.7)
        except RuntimeError:failed=True
        assert failed and engine.steps==0 and not engine.trace
    else:
        engine.step(.7);assert engine.trace[0][2]>24
    saved=engine.export_sites()
    def check():
        if rank==0:
            actual=np.concatenate([v.to_numpy() for v in saved])
            expected=vector if rollback else expm(-.35j*matrix)@vector
            np.testing.assert_allclose(actual,expected,rtol=2e-8,atol=2e-9)
    agree(check)
    # A bad argument on only one rank must fail collectively without a hang.
    failed=False
    try:engine.step(float('nan') if rank==size-1 else .1)
    except RuntimeError:failed=True
    assert failed
    if size>1:
        failed=False
        try:engine.step(.1 if rank==0 else .2)
        except ValueError:failed=True
        assert failed
    return dict(nset=nset,dynamic_depth=None if rollback else engine.trace[0][2],rollback=rollback,localized=localized)

results=[exact_coupled(),exact_coupled(localized=True),exact_coupled(nset=5,localized=True),exact_coupled(True)]
from renormalizer import BasisSHO,Op
from renormalizer.tn import BasisTree,TTNS,MsTTNS,MsTTNO
from renormalizer.utils import EvolveConfig,EvolveMethod
from renormalizer._core.ms_ttns import NativeMsTtns
for batch in [False,True]:
    np.random.seed(882)
    bases=[BasisSHO(i,1.,2) for i in range(4)];tree=BasisTree.binary(bases)
    components=[TTNS.random(tree,0,4).to_complex() for a in range(4)]
    for a,c in enumerate(components):c.root.tensor*=np.sqrt((a+1)/10)*np.exp(.2j*a)
    state=MsTTNS.from_ttns_list(components);state.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps,adaptive=False)
    terms=[[None]*4 for _ in range(4)]
    for a in range(4):
        terms[a][a]=[Op(r'b^\dagger b',i,.1*(i+a+1)) for i in range(4)]
        if a<3:terms[a][a+1]=terms[a+1][a]=Op('I',0,.07)
    operator=MsTTNO(tree,terms,nset=4)
    if not batch:
        if rank==size-1:state.coeff=2
        failed=False
        try:facade.NativeMpiMsTtns.from_python(state,operator,device=args.device)
        except RuntimeError:failed=True
        state.coeff=1;assert failed
    native=facade.NativeMpiMsTtns.from_python(state,operator,device=args.device,batch_pairs=batch)
    reference=NativeMsTtns.from_python(state,operator,device=args.device,batch_pairs=batch) if rank==0 else None
    dense=lambda s:np.concatenate([c.todense(order=bases).ravel() for c in s.ttns_list])
    snapshot=None;error=0.
    for step in range(3):
        native.step(.02);actual=native.to_python();population=native.populations()
        def check():
            global snapshot,error
            if rank==0:
                reference.step(.02);expected=reference.to_python()
                error=max(error,float(np.max(np.abs(dense(actual)-dense(expected)))))
                np.testing.assert_allclose(dense(actual),dense(expected),rtol=2e-9,atol=2e-10)
                np.testing.assert_allclose(population,reference.populations(),atol=2e-11)
                if snapshot is None:snapshot=(actual,dense(actual).copy())
                np.testing.assert_array_equal(dense(snapshot[0]),snapshot[1])
        agree(check)
        assert all(t.device==-1 for _,t in native.state.export_owned_sites())
        assert len(native.owned_arrays())==native.nn*native.placement.count(rank)
    results.append(dict(batch=batch,max_wavefunction_difference_root=error))
bus=None
if args.device>=0:
    import cupy as cp
    bus=cp.cuda.Device(0).pci_bus_id
print(json.dumps(dict(rank=rank,ranks=size,device=args.device,gpu_bus=bus,passed=True,results=results)),flush=True)
