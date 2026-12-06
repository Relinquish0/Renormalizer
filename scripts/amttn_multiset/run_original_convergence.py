"""AMTTN fixed-chi benchmark retaining each reference's native convergence.

The only Python adaptations are common SVD / sweep traversal and passive
logging. The installed expm_krylov and pristine pyTTN expmv are never replaced.
"""
import renormalizer
import argparse,gc,hashlib,json,os,socket,sys
from pathlib import Path
from time import perf_counter
import numpy as np
try:
    import cupy as cp
except ImportError:
    cp=None
import model
from reference_policy import install

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('mode',choices=['freeze','python','native','pyttn'])
p.add_argument('--chi',type=int,required=True)
p.add_argument('--n',type=int,default=25);p.add_argument('--d',type=int,default=128)
p.add_argument('--steps',type=int,default=100)
p.add_argument('--root',type=Path,required=True)
p.add_argument('--output',type=Path)
p.add_argument('--cache-gib',type=float,default=2.)
p.add_argument('--initial-dir',type=Path)
p.add_argument('--probe',action='store_true',help='Timing probe only; omit full-state export and mark it unaccepted')
p.add_argument('--no-batch',action='store_true')
p.add_argument('--svd-workers',type=int,default=4)
p.add_argument('--device',choices=['cpu','gpu'],default='gpu')
p.add_argument('--allow-other-gpu',action='store_true',help='Separate fallback-hardware experiment')
args=p.parse_args()
if args.device=='gpu':
    if cp is None:raise RuntimeError('CuPy is required for the GPU benchmark')
    assert cp.cuda.runtime.getDeviceCount()==1
    gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    if not args.allow_other_gpu:assert gpu=='NVIDIA A100-SXM4-80GB',gpu
else:
    from renormalizer.mps.backend import USE_GPU
    assert not USE_GPU,'hide CUDA devices for the independent CPU correctness check'
    gpu='CPU correctness check only'
managed_pool=None
managed_api=None
if args.device=='gpu' and os.environ.get('AMTTN_MANAGED_ALLOC')=='1':
    import ctypes
    props=cp.cuda.runtime.getDeviceProperties(0)
    assert props['managedMemory'] and props['concurrentManagedAccess']
    managed_pool=cp.cuda.MemoryPool(cp.cuda.malloc_managed)
    cp.cuda.set_allocator(managed_pool.malloc)
    managed_api=ctypes.CDLL(None)
    for key in ['allocations','bytes_requested','failures']:
        getattr(managed_api,'amttn_managed_'+key).restype=ctypes.c_ulonglong
if args.mode=='freeze':
    print(model.freeze(args.root,args.chi,args.n,args.d),flush=True);raise SystemExit()
assert args.output is not None
assert len(os.sched_getaffinity(0))==1
folder=args.initial_dir or args.root/('initial-n%d-d%d-chi%d'%(args.n,args.d,args.chi))
spec=model.load_spec(folder);args.output.parent.mkdir(parents=True,exist_ok=True)
sync=(lambda:cp.cuda.runtime.deviceSynchronize()) if args.device=='gpu' else (lambda:None)
report=dict(mode=args.mode,chi=args.chi,N=args.n,D=args.d,g=model.G,J=model.J,dt=model.DT,steps=args.steps,
    status='setup',node=socket.gethostname(),device=args.device,gpu=gpu,
    gpu_bus=cp.cuda.Device(0).pci_bus_id if args.device=='gpu' else None,
    cpu=next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),
    affinity=sorted(os.sched_getaffinity(0)),job=os.environ['SLURM_JOB_ID'],source=renormalizer.__file__,
    dtype='complex128',adaptive=False,set_freezing=False,
    policy='original-convergence-svd-v2',initial_metadata_sha256=model.digest(folder/'metadata.json'),
    driver_sha256=model.digest(__file__),model_sha256=model.digest(Path(model.__file__)),
    policy_sha256=model.digest(Path(__file__).with_name('reference_policy.py')),
    setup_seconds=None,evolution_seconds=[],observation_seconds=[],output_seconds=[],population=[],rmsd=[],
    native_transfers=[],observation_transfers=[],native_steps=0,python_numeric_guard=False)
report['cupy_accelerators']=os.environ.get('CUPY_ACCELERATORS','default')
report['paper_J']=1.;report['hopping_coefficient']=model.J
report['freeze_saturated_nodes']=False
import inspect
from renormalizer.lib import expm_krylov
report['python_krylov_sha256']=model.digest(inspect.getfile(expm_krylov))
report['convergence']=(dict(kind='pyttn-original-adaptive-expmv',krylov_dim=24,expmv_tol=1e-10)
    if args.mode=='pyttn' else dict(kind='python-dynamic-allclose',block_size=50,rtol=1e-8,atol=1e-10,
                                   iteration_limit='local vector dimension',breakdown='100*n*float64_eps'))
import importlib.metadata
report['versions']={name:importlib.metadata.version(name) for name in ['numpy','scipy','opt_einsum']}
report['versions']['cupy']=cp.__version__ if cp is not None else None
report['allocation_policy']='managed fallback' if os.environ.get('AMTTN_MANAGED_ALLOC')=='1' else 'resident'
if args.device=='gpu':
    properties=cp.cuda.runtime.getDeviceProperties(0)
    report['cuda_runtime']=cp.cuda.runtime.runtimeGetVersion()
    report['cuda_driver']=cp.cuda.runtime.driverGetVersion()
    report['gpu_memory_bytes']=int(properties['totalGlobalMem'])
    report['managed_memory_support']=bool(properties['managedMemory'])
    report['concurrent_managed_access']=bool(properties['concurrentManagedAccess'])
def save():
    if managed_api is not None:
        report['managed_interposer']={key:int(getattr(managed_api,'amttn_managed_'+key)())
                                      for key in ['allocations','bytes_requested','failures']}
        report['managed_cupy_pool_bytes']=managed_pool.total_bytes()
        report['managed_paging_note']='Implicit driver migration is not included in explicit transfer counters.'
    args.output.write_text(json.dumps(report,indent=2))

try:
    start=perf_counter()
    native=None;sweep=None;python_trace=[];sweeps=0
    if args.mode=='pyttn':
        import pyttn.ttnpp
        file=Path(pyttn.ttnpp.__file__).resolve();assert file.parent==args.root/'src/pyttn'
        report['pyttn_binary_sha256']=model.digest(file)
        import subprocess
        dependencies=subprocess.check_output(['ldd',str(file)],text=True)
        assert 'libmatched' not in dependencies,'Old convergence adapter is linked'
        report['pyttn_matched_helper_linked']=False
        import tarfile
        with tarfile.open(args.root/'pyttn-upstream.tgz') as archive:
            numerical_sources={}
            for name in ['ttnpp/utils/iterative_linear_algebra/expmv.hpp',
                         'ttnpp/ttns_lib/sweeping_algorithm/update/tdvp_engine.hpp']:
                pristine=archive.extractfile('upstream/'+name).read()
                assert (args.root/'src'/name).read_bytes()==pristine
                numerical_sources[name]=hashlib.sha256(pristine).hexdigest()
        report['pyttn_pristine_numerical_sources']=numerical_sources
        state,operator,sweep=model.build_pyttn(folder,spec,backend='cuda' if args.device=='gpu' else 'blas')
        if args.device=='gpu':report['pyttn_grouped_gemm_limits']=pyttn.ttnpp.cuda.get_grouped_gemm_limits()
        def advance(dt):sweep.dt=dt;sweep.step(state,operator)
        def populations():return np.real(state.set_weights())
    else:
        if args.mode=='python':python_trace=install()
        report['setup_stage']='building Python reference';save()
        state,operator=model.build_reno(folder,spec)
        if args.mode=='native':
            from renormalizer._core.ms_ttns import NativeMsTtns
            from renormalizer._core.engine import require
            report['setup_stage']='importing resident program';save()
            native=NativeMsTtns.from_python(state,operator,0 if args.device=='gpu' else -1,policy='python-ms-svd-v2',cache_bytes=int(args.cache_gib*1024**3),batch_pairs=not args.no_batch,svd_workers=args.svd_workers)
            assert native.state.python_lanczos and native.state.krylov_rtol==1e-8 and native.state.krylov_atol==1e-10
            report.update(binary_sha256=model.digest(require().__file__),native_instructions=native.instruction_count,
                          native_planned_instructions=native.planned_instruction_count,svd_count_per_step=native.svd_count)
            report['identity_pairs']=native.identity_pairs
            report['batch_pairs']=not args.no_batch
            report['svd_workers']=args.svd_workers
            assert native.state.steps==0 and native.trace.size==0
            def forbidden(*a,**k):raise RuntimeError('Python numerical kernel called during resident Multiset sweep')
            from renormalizer.tn import multiset_time_evolution as ev
            for name in ['evolve_1site','evolve_0site','_tdvp_ps_forward','_tdvp_ps_backward','expm_krylov']:
                setattr(ev,name,forbidden)
            if cp is not None:cp.linalg.svd=forbidden
            report['python_numeric_guard']=True
            def advance(dt):native.step(dt)
            def populations():
                before=native.context.stats;value=native.populations();after=native.context.stats
                report['observation_transfers'].append({k:after[k]-before[k] for k in ['h2d_bytes','d2h_bytes']})
                return value
            state=None;operator=None;gc.collect()
        else:
            from renormalizer.tn import multiset_time_evolution as ev
            assert ev.expm_krylov is expm_krylov
            def advance(dt):
                global state
                state=state.evolve(operator,dt,normalize=False)
            def populations():return state.population()
    sync();report['setup_seconds']=perf_counter()-start
    initial=np.asarray(populations());sync()
    np.testing.assert_allclose(initial,np.eye(args.n)[args.n//2],atol=1e-12)
    report['population'].append(initial.tolist());report['rmsd'].append(0.)
    tracefile=args.output.with_suffix('.trace')
    report['status']='evolving';save();sync();start=perf_counter()
    for step in range(1,args.steps+1):
        before=native.context.stats if native else None
        t0=perf_counter()
        for j,dt in enumerate(model.physical_substeps(step)):
            sub_start=perf_counter();advance(dt)
            sweeps+=1
            if step==1:
                sync();print(args.mode,args.chi,'startup',j+1,perf_counter()-sub_start,flush=True)
        sync();gc.collect();report['evolution_seconds'].append(perf_counter()-t0)
        report['sweeps']=sweeps
        if native:
            after=native.context.stats
            report['native_steps']=native.state.steps
            report['max_krylov_so_far']=int(native.trace[:,2].max())
            report['native_transfers'].append({k:after[k]-before[k] for k in ['h2d_bytes','d2h_bytes','system_allocations','system_frees','pack_bytes','transpose_gemms','batched_gemms','batched_pairs','pointer_h2d_bytes']})
        t0=perf_counter();pop=np.asarray(populations());sync()
        report['observation_seconds'].append(perf_counter()-t0)
        assert np.isfinite(pop).all() and abs(pop.sum()-1)<1e-8 and pop.min()>-1e-10
        report['population'].append(pop.tolist())
        report['rmsd'].append(float(np.sqrt(np.dot((np.arange(args.n)-args.n//2)**2,pop))))
        t0=perf_counter()
        if step%20==0 or step==args.steps:
            import h5py
            with h5py.File(args.output.with_suffix('.h5'),'w') as f:
                f['t']=np.arange(step+1)*model.DT;f['population']=np.array(report['population']);f['RMSD']=report['rmsd']
        report['output_seconds'].append(perf_counter()-t0)
        save();print(args.mode,args.chi,step,report['evolution_seconds'][-1],report['rmsd'][-1],flush=True)
    sync();report['workload_seconds']=perf_counter()-start
    if native:
        native.trace.tofile(tracefile);report['context_stats']=native.context.stats
        assert native.state.steps==args.steps+9
    elif args.mode=='python':np.asarray(python_trace,dtype=np.int32).tofile(tracefile)
    forward=[]
    def visit(i):
        for child in spec['nodes'][i]['children']:visit(child)
        shape=spec['nodes'][i]['shape'];forward.append((i,int(np.prod(shape))*args.n,1))
        if i:forward.append((i,shape[-1]**2*args.n,-1))
    visit(0);expected=np.array(forward+forward[::-1])
    assert sweeps==args.steps+9
    if args.mode!='pyttn':
        trace=np.fromfile(tracefile,np.int32).reshape(-1,4)
        for local in trace.reshape(sweeps,len(expected),4):np.testing.assert_array_equal(local[:,[0,1,3]],expected)
        report.update(solves=len(trace),matvecs=int(trace[:,2].sum()),max_krylov=int(trace[:,2].max()),
                      sweep_sha256=hashlib.sha256(expected.astype('<i4').tobytes()).hexdigest())
        assert np.all((trace[:,2]>=1)&(trace[:,2]<=trace[:,1]))
    else:
        # pyTTN can subdivide each local time interval internally. Do not
        # replace its expmv to force common iteration counts or trace layout.
        report['internal_krylov_trace']='not instrumented; original expmv retained'
    if args.probe:
        report.update(status='timing_probe',total_evolution_seconds=sum(report['evolution_seconds']),
                      total_observation_seconds=sum(report['observation_seconds']))
        save();raise SystemExit()
    report['status']='exporting';save();t0=perf_counter()
    if native:state=native.to_python()
    model.export_state(args.output.with_suffix('.final'),state,spec,args.mode)
    report['export_seconds']=perf_counter()-t0
    report['status']='completed';report['total_evolution_seconds']=sum(report['evolution_seconds'])
    report['total_observation_seconds']=sum(report['observation_seconds']);save()
except Exception as exc:
    report.update(status='failed',error=repr(exc));save();raise
