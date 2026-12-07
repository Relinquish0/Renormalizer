"""One/four GPU full-sweep control with native global convergence and NVML."""
import renormalizer
import argparse,gc,hashlib,inspect,json,os,resource,socket,sys
from pathlib import Path
from time import perf_counter
import numpy as np
import cupy as cp
import model
from gpu_memory_sampler import GpuMemorySampler
from renormalizer._core.ms_ttns import NativeMsTtns
from renormalizer._core.engine import require

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--chi',type=int,required=True);p.add_argument('--gpus',type=int,choices=[1,4],required=True)
p.add_argument('--steps',type=int,default=100);p.add_argument('--n',type=int,default=25);p.add_argument('--d',type=int,default=128)
p.add_argument('--gpu-family',choices=['V100','A100'],default='V100')
args=p.parse_args();assert len(os.sched_getaffinity(0))==1
assert cp.cuda.runtime.getDeviceCount()>=args.gpus
buses=[cp.cuda.Device(i).pci_bus_id for i in range(args.gpus)]
props=[cp.cuda.runtime.getDeviceProperties(i) for i in range(args.gpus)]
assert all(args.gpu_family in v['name'].decode() for v in props)
managed=os.environ.get('AMTTN_MANAGED_ALLOC')=='1';managed_pool=None
if managed:
    assert all(v['managedMemory'] and v['concurrentManagedAccess'] for v in props)
    managed_pool=cp.cuda.MemoryPool(cp.cuda.malloc_managed);cp.cuda.set_allocator(managed_pool.malloc)
folder=args.root/('initial-n%d-d%d-chi%d'%(args.n,args.d,args.chi));spec=model.load_spec(folder)
assert (spec['N'],spec['D'],spec['chi'])==(args.n,args.d,args.chi)
args.output.parent.mkdir(parents=True,exist_ok=True)
sampler=GpuMemorySampler(buses)
report=dict(status='setup',mode='native-%dgpu'%args.gpus,gpus=args.gpus,chi=args.chi,N=args.n,D=args.d,
    g=model.G,J=model.J,dt=model.DT,steps=args.steps,node=socket.gethostname(),job=os.environ['SLURM_JOB_ID'],
    pid=os.getpid(),gpu=[v['name'].decode() for v in props],gpu_bus=buses,
    gpu_family=args.gpu_family,gpu_memory_capacity_bytes=[int(v['totalGlobalMem']) for v in props],
    peer_transport=os.environ.get('RENO_GPU_PEER_COPY','cuda-peer'),
    cpu=next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),
    affinity=sorted(os.sched_getaffinity(0)),dtype='complex128',allocation_policy='managed' if managed else 'device',
    policy='original-convergence-set-sharded-v1',initial_sha256=model.digest(folder/'metadata.json'),
    driver_sha256=model.digest(__file__),model_sha256=model.digest(Path(model.__file__)),
    sampler_sha256=model.digest(Path(__file__).with_name('gpu_memory_sampler.py')),
    facade_sha256=model.digest(inspect.getfile(NativeMsTtns)),binary_sha256=model.digest(require().__file__),
    convergence=dict(kind='python-dynamic-allclose',block_size=50,rtol=1e-8,atol=1e-10,breakdown='100*n_global*float64_eps'),
    population=[],rmsd=[],evolution_seconds=[],observation_seconds=[],output_seconds=[],transfers=[],sweeps=0)
import importlib.metadata
report['versions']={name:importlib.metadata.version(name) for name in ['numpy','scipy','nvidia-ml-py']}
report['versions']['cupy']=cp.__version__;report['versions']['python']=sys.version
report['cuda_driver']=cp.cuda.runtime.driverGetVersion();report['cuda_runtime']=cp.cuda.runtime.runtimeGetVersion()
report['source_revision']=(args.root/'SOURCE_REVISION').read_text().strip() if (args.root/'SOURCE_REVISION').exists() else 'unrecorded'
report['svd']='float64/complex128 thin gesvd O/S; fixed rank'
def sync(native):
    for context in native.contexts:context.synchronize()
def save():
    report['memory']=sampler.snapshot();report['host_peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    args.output.write_text(json.dumps(report,indent=2))
try:
    start=perf_counter();state,operator=model.build_reno(folder,spec)
    native=NativeMsTtns.from_python(state,operator,devices=list(range(args.gpus)),policy='python-ms-svd-v2')
    report['placement']=list(native.placement);report['per_gpu_cache_bytes']=[c.stats['cache_limit_bytes'] for c in native.contexts]
    if args.gpus>1:report['peer_capability']=list(native.state.peer_access)
    state=None;operator=None;gc.collect();sync(native);report['setup_seconds']=perf_counter()-start
    from renormalizer.tn import multiset_time_evolution as ev
    def forbidden(*a,**kw):raise RuntimeError('Python numerical fallback used in native sweep')
    for name in ['evolve_1site','evolve_0site','_tdvp_ps_forward','_tdvp_ps_backward','expm_krylov']:setattr(ev,name,forbidden)
    cp.linalg.svd=forbidden;report['python_numeric_guard']=True
    pop=native.populations();np.testing.assert_allclose(pop,np.eye(args.n)[args.n//2],atol=1e-12)
    report['population'].append(pop.tolist());report['rmsd'].append(0.)
    sampler.set_phase('evolution');report['status']='evolving';save();sync(native);start=perf_counter()
    for step in range(1,args.steps+1):
        before=native.context.stats;t0=perf_counter()
        for j,dt in enumerate(model.physical_substeps(step)):
            sub=perf_counter();native.step(dt);report['sweeps']+=1
            if step==1:sync(native);print(args.gpus,args.chi,'startup',j+1,perf_counter()-sub,flush=True)
        sync(native);gc.collect();report['evolution_seconds'].append(perf_counter()-t0)
        after=native.context.stats
        report['transfers'].append({k:after[k]-before[k] for k in ['h2d_bytes','d2h_bytes','peer_bytes','pack_bytes']})
        t0=perf_counter();pop=native.populations();sync(native);report['observation_seconds'].append(perf_counter()-t0)
        assert np.isfinite(pop).all() and abs(pop.sum()-1)<1e-8 and pop.min()>-1e-10
        report['population'].append(pop.tolist());report['rmsd'].append(float(np.sqrt(np.dot((np.arange(args.n)-args.n//2)**2,pop))))
        report['max_krylov_so_far']=int(native.trace[:,2].max())
        t0=perf_counter()
        if step%20==0 or step==args.steps:
            import h5py
            with h5py.File(args.output.with_suffix('.h5'),'w') as f:
                f['t']=np.arange(step+1)*model.DT;f['population']=report['population'];f['RMSD']=report['rmsd']
        report['output_seconds'].append(perf_counter()-t0)
        save();print(args.gpus,args.chi,step,report['evolution_seconds'][-1],report['rmsd'][-1],flush=True)
    sync(native);report['workload_seconds']=perf_counter()-start
    report['per_gpu_context_stats']=[c.stats for c in native.contexts]
    assert native.state.steps==report['sweeps']==args.steps+9
    trace=native.trace;trace.tofile(args.output.with_suffix('.trace'))
    report['max_krylov']=int(trace[:,2].max());report['solves']=len(trace)
    report['trace_order_sha256']=hashlib.sha256(trace[:,[0,1,3]].astype('<i4').tobytes()).hexdigest()
    report['status']='exporting';sampler.set_phase('export');save();t0=perf_counter()
    model.export_state(args.output.with_suffix('.final'),native.to_python(),spec,'native')
    report['export_seconds']=perf_counter()-t0
    report['host_peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    report['status']='completed';report['memory']=sampler.close()
    args.output.write_text(json.dumps(report,indent=2))
except Exception as error:
    report.update(status='failed',error=repr(error));save();sampler.close()
    if isinstance(error,cp.cuda.memory.OutOfMemoryError) or 'out of memory' in str(error).lower():sys.exit(86)
    raise
