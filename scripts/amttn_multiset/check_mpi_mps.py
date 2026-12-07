"""Native QR MPS sweep against the retained original Python MPS solver."""
import argparse,importlib.util,json,os,sys
from pathlib import Path
import numpy as np
from mpi_loader import load
p=argparse.ArgumentParser();p.add_argument('--engine',type=Path,required=True);p.add_argument('--repo',type=Path,required=True)
p.add_argument('--device',type=int,default=-1);args=p.parse_args()
if args.device>=0:
    rank=int(os.environ.get('OMPI_COMM_WORLD_LOCAL_RANK','0'));visible=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    os.environ['CUDA_VISIBLE_DEVICES']=visible[0 if len(visible)==1 else rank];os.environ['RENO_GPU']='0'
core,facade=load(args.engine,args.repo);rank,size=facade.initialize()
from mpi4py import MPI
name='renormalizer._core.mpi_mps'
spec=importlib.util.spec_from_file_location(name,str(args.repo/'renormalizer/_core/mpi_mps.py'))
module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
from renormalizer.model import HolsteinModel,Mol,Phonon
from renormalizer.utils import Quantity
from renormalizer.multiset import MultisetChargeDiffusionDynamics

def checked(work):
    message=''
    try:work()
    except Exception as error:message=repr(error)
    core.mpi_agree_error(message)

rng=np.random.default_rng(814)
for shape in [(9,4),(4,4)]:
    array=rng.normal(size=shape)+1j*rng.normal(size=shape)
    context=core.Context(args.device);t=core.Tensor.from_numpy(np.asfortranarray(array),context)
    q,r=core.qr_split_many([t])[0]
    np.testing.assert_allclose(q.to_numpy()@r.to_numpy(),array,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(q.to_numpy().conj().T@q.to_numpy(),np.eye(shape[1]),atol=1e-12)

n=4;ph=Phonon.simple_phonon(Quantity(1),Quantity(np.sqrt(2)*.5),2)
j=np.diag(np.ones(n-1),1)+np.diag(np.ones(n-1),-1)
model=HolsteinModel([Mol(Quantity(0),[ph])]*n,j,scheme=2)
observables={k:False for k in ['energy','r_square','ph_occupations','S_all','S_maxbond_eachset','S_maxbond',
                              'S_maxbond_normed','S_maxbond_unnormed','rho','coherent_length','trace','purity']}
observables['e_occupations']=True
job=MultisetChargeDiffusionDynamics(model=model,max_bonddim=4,initial_site=2,stop_at_edge=False,
    if_startup_substeps=False,if_rdm=False,observables=observables)
native=module.NativeMpiMps.from_reference(job.latest_mps,job.ms_model,MPI.COMM_WORLD,device=args.device)
uncached=module.NativeMpiMps.from_reference(job.latest_mps,job.ms_model,MPI.COMM_WORLD,device=args.device)
uncached.state.cache_environments=False
maximum=0.
for step in range(3):
    native.step(.02);uncached.step(.02);actual=native.dense();other=uncached.dense();population=native.populations()
    def check():
        global maximum
        if rank:return
        job.evolve(evolve_dt=.02,nsteps=1)
        expected=np.concatenate([row.todense().reshape(-1)*row.coeff for row in job.latest_mps.msmps])
        maximum=max(maximum,float(np.max(np.abs(actual-expected))))
        np.testing.assert_allclose(actual,expected,rtol=2e-8,atol=2e-9)
        np.testing.assert_allclose(actual,other,rtol=1e-11,atol=1e-12)
        np.testing.assert_allclose(population,np.sum(np.abs(expected.reshape(n,-1))**2,axis=1),atol=1e-10)
    checked(check)
assert len(native.trace)==(4*n-2)*3
print(json.dumps(dict(passed=True,rank=rank,ranks=size,device=args.device,maximum_wavefunction_difference_root=maximum,
                      qr=True,cached_vs_uncached=True,half_sweeps='right-to-left then left-to-right')),flush=True)
