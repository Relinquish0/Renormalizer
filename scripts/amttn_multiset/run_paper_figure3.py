"""Figure 3 model, original Python or native MPI MPS; only 1/2/4 GPUs.

The original source is a read-only snapshot. Mathematical settings are the
21x21 open Holstein grid, chi64, D8, J=omega=1, g=.5, dt=.1, five steps,
QR, initial/growth Krylov blocks24 and original global allclose convergence.
"""
import argparse,gc,hashlib,json,os,resource,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('mode',choices=['python','cpp'])
p.add_argument('--repo',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
p.add_argument('--engine',type=Path);p.add_argument('--output',type=Path,required=True)
p.add_argument('--expected-prefix',type=Path,required=True)
p.add_argument('--side',type=int,default=21);p.add_argument('--d',type=int,default=8)
p.add_argument('--chi',type=int,default=64);p.add_argument('--steps',type=int,default=5)
p.add_argument('--dt',type=float,default=.1);p.add_argument('--cpu',action='store_true')
p.add_argument('--no-export',action='store_true');p.add_argument('--functional-check',action='store_true')
args=p.parse_args()
if args.functional_check and (args.side**2>25 or args.steps>3 or args.chi>64):
    raise RuntimeError('Functional checks cannot be used for the full paper benchmark')
if Path(sys.prefix).resolve()!=args.expected_prefix.resolve():raise RuntimeError('Wrong development interpreter')
local_rank=int(os.environ.get('OMPI_COMM_WORLD_LOCAL_RANK',os.environ.get('SLURM_LOCALID','0')))
if args.cpu:os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['RENO_NO_GPU']='1'
else:
    devices=[v for v in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if v]
    if not devices:raise RuntimeError('A Slurm GPU allocation is required')
    os.environ['CUDA_VISIBLE_DEVICES']=devices[0 if len(devices)==1 else local_rank];os.environ['RENO_GPU']='0'
for key,value in dict(NROW=args.side,NCOL=args.side,OMEGA_0=1,J=1,G=.5,NU_MAX=args.d,MAX_BONDDIM=args.chi,
                      PERIODIC=0,EVOLVE_DT=args.dt,NSTEPS=args.steps,RENO_MS_KRYLOV_BLOCK=24,
                      RENO_MS_SHARD_STAGE=4,RENO_MPI_KRYLOV_MODE='distributed',RENO_MPI_ALLREDUCE_MODE='host').items():
    os.environ[key]=str(value)
os.environ['RENO_MULTISET_CORE']='python';os.environ['RENO_QN_BACKEND']='python';os.environ['RENO_CONTRACTION_BACKEND']='python'
sys.setrecursionlimit(10000);sys.path.insert(0,str(args.reference))
from mpi4py import MPI
comm=MPI.COMM_WORLD;rank=comm.Get_rank();size=comm.Get_size()
if size not in [1,2,4]:raise RuntimeError('Only the requested 1/2/4 GPU configurations are enabled')
core=native_class=None
if args.mode=='cpp':
    from paper_reference_loader import load_native
    core,native_class=load_native(args.engine,args.repo)
import numpy as np
import mpi_common,mpi_shard_patch,mpi_krylov_patch,mpi_apply_hop_patch
import renormalizer
if os.path.commonpath([str(Path(renormalizer.__file__).resolve()),str(args.reference.resolve())])!=str(args.reference.resolve()):
    raise RuntimeError('Reference import did not resolve to the recorded snapshot')
if size>1:
    mpi_apply_hop_patch.install_patch();mpi_krylov_patch.install_patch();mpi_shard_patch.install_patch()
from holstein import HolsteinConfig,build_model,LIGHTWEIGHT_OBSERVABLES
from renormalizer.multiset import MultisetChargeDiffusionDynamics
from renormalizer.mps.backend import USE_GPU
from renormalizer.lib.krylov import krylov as serial_krylov
# This is the allocation quantum used by the archived 1gpu_growth24 case;
# the convergence function and its thresholds are left intact.
serial_krylov.GROWTH_STEP=24
if not args.cpu and not USE_GPU:raise RuntimeError('Refusing a CPU fallback in a V100 benchmark')
from gpu_memory_sampler import GpuMemorySampler
sampler=None;bus=None;gpu='CPU correctness check'
if not args.cpu:
    import cupy as cp
    bus=cp.cuda.Device(0).pci_bus_id;gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    if 'V100' not in gpu and not args.functional_check:raise RuntimeError('Paper benchmark requires V100 hardware')
    sampler=GpuMemorySampler([bus],interval=.1)
args.output.mkdir(parents=True,exist_ok=True);folder=args.output/('rank%d'%rank);folder.mkdir(exist_ok=True)
file=folder/'report.json'
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
report=dict(status='setup',mode=args.mode,rank=rank,ranks=size,gpu=gpu,gpu_bus=bus,
    functional_check=args.functional_check,
    node=os.uname().nodename,job=os.environ.get('SLURM_JOB_ID'),dtype='complex128',startup_substeps=False,
    side=args.side,N=args.side**2,D=args.d,chi=args.chi,J=1.,omega=1.,g=.5,dt=args.dt,steps=args.steps,
    boundary='open',observables=['e_occupations'],decomposition='reduced QR; R-direction uses transpose QR',
    krylov_initial_block=24,krylov_growth_block=24,rtol=1e-8,atol=1e-10,adaptive=False,
    prefix=sys.prefix,reference_module=renormalizer.__file__,reference_model_sha256=sha(Path(renormalizer.__file__).parent/'multiset/multiset_model.py'),
    reference_krylov_sha256=sha(Path(renormalizer.__file__).parent/'lib/krylov/krylov.py'),
    driver_sha256=sha(__file__),engine_sha256=sha(args.engine) if args.engine else None,
    omp=os.environ.get('OMP_NUM_THREADS'),affinity=sorted(os.sched_getaffinity(0)),
    population=[],step_seconds=[],output_seconds=[])
def save():
    if sampler:report['memory']=sampler.snapshot()
    report['host_peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    temp=file.with_suffix('.tmp');temp.write_text(json.dumps(report,indent=2));temp.replace(file)
def agree(work):
    message=''
    try:work()
    except Exception as error:message=repr(error)
    messages=comm.allgather(message)
    if any(messages):raise RuntimeError(messages)
try:
    start=time.perf_counter();cfg=HolsteinConfig();model=build_model(cfg)
    job=MultisetChargeDiffusionDynamics(model=model,max_bonddim=cfg.max_bonddim,initial_site=cfg.initial_site,
        stop_at_edge=False,if_startup_substeps=False,if_rdm=False,observables=LIGHTWEIGHT_OBSERVABLES)
    job.ms_model._tdvp_inplace=True
    n=cfg.n_sites;counts=[n//size+(r<n%size) for r in range(size)]
    first=sum(counts[:rank]);owned=list(range(first,first+counts[rank]));report['owned']=owned
    initial_hashes={};vacuum={};profile=None
    for a in owned:
        row=job.latest_mps.msmps[a];profile=[list(t.shape) for t in row]
        h=hashlib.sha256();v=np.ones(1,dtype=complex)
        for tensor in row:
            value=np.asarray(tensor.array);h.update(np.asarray(value,dtype=complex).tobytes(order='C'))
            v=v@value[:,0,:]
        amplitude=v[0]*row.coeff
        initial_hashes[str(a)]=h.hexdigest();vacuum[str(a)]=[float(amplitude.real),float(amplitude.imag)]
    report['initial_tensor_hashes']=initial_hashes;report['vacuum_overlap']=vacuum;report['profile']=profile
    report['energy_offset']=float(job.ms_model._energy_offset)
    report['initial_dtype']=str(job.latest_mps.msmps[owned[0]].dtype)
    report['setup_seconds']=comm.allreduce(time.perf_counter()-start,op=MPI.MAX)
    native=None;precision_import=0.;reference_trace=[]
    sequence=[]
    for site in reversed(range(n)):
        sequence.append((site,1))
        if site:sequence.append((site-1,-1))
    for site in range(n):
        sequence.append((site,1))
        if site<n-1:sequence.append((site,-1))
    if args.mode=='cpp':
        native=native_class.from_reference(job.latest_mps,job.ms_model,comm,device=-1 if args.cpu else 0,consume=True)
        report['compile_seconds']=comm.allreduce(native.compile_seconds,op=MPI.MAX)
        precision_import=comm.allreduce(native.precision_import_seconds,op=MPI.MAX)
        report['precision_import_seconds']=precision_import
        job=model=None;gc.collect()
        if not args.cpu:cp.get_default_memory_pool().free_all_blocks()
        from renormalizer.multiset import multiset_model as mm
        def forbidden(*a,**kw):raise RuntimeError('Python numerical fallback during native MPS evolution')
        mm.expm_krylov=forbidden
        if not args.cpu:cp.linalg.qr=forbidden
        report['python_numeric_guard']=True
    else:
        from renormalizer.multiset import multiset_model as mm
        original_expm=mm.expm_krylov
        def recording_expm(operator,dt,value,*positional,**keywords):
            result,iterations=original_expm(operator,dt,value,*positional,**keywords)
            site,sign=sequence[len(reference_trace)%len(sequence)]
            if (complex(dt).imag<0)!=(sign==1):raise RuntimeError('Reference sweep direction differs from paper protocol')
            total=int(value.size)*n//len(owned) if size>1 else int(value.size)
            reference_trace.append((site,total,int(iterations),sign))
            return result,iterations
        mm.expm_krylov=recording_expm
    if sampler:sampler.set_phase('evolution')
    report['status']='evolving';agree(save);comm.Barrier();begin=time.perf_counter()
    initial=np.eye(n)[cfg.initial_site]
    report['population'].append(initial.tolist())
    for step in range(1,args.steps+1):
        t0=time.perf_counter()
        if native:
            native.step(args.dt);pop=native.populations()
        else:
            job.evolve(evolve_dt=args.dt,nsteps=1)
            pop=np.asarray(job.e_occupations_array[-1]) if rank==0 else None
            pop=comm.bcast(pop,root=0)
        seconds=comm.allreduce(time.perf_counter()-t0,op=MPI.MAX)
        report['step_seconds'].append(seconds);report['population'].append(np.asarray(pop).tolist())
        agree(lambda:np.testing.assert_allclose(np.sum(pop),1.,atol=1e-8,rtol=0))
        t0=time.perf_counter();agree(save);report['output_seconds'].append(comm.allreduce(time.perf_counter()-t0,op=MPI.MAX))
        if rank==0:print(args.mode,size,'step',step,'seconds',seconds,flush=True)
    comm.Barrier();report['evolution_wall_seconds']=comm.allreduce(time.perf_counter()-begin,op=MPI.MAX)
    report['workload_seconds']=report['evolution_wall_seconds']+precision_import
    report['timing_scope']='five evolve+observe+report steps; native first precision import included, graph compilation excluded'
    if native:
        report['core_compute_stats']=native.compute_context.stats;report['core_host_stats']=native.host_context.stats
        report['basis_peak_capacity_bytes']=native.state.basis_peak_bytes;report['trace_count']=len(native.trace)
        trace=native.trace.copy();trace[:,0]=native.nn-1-trace[:,0]
        report['trace_order_sha256']=hashlib.sha256(trace[:,[0,1,3]].astype('<i8').tobytes()).hexdigest()
    else:
        trace=np.asarray(reference_trace,dtype=np.int64).reshape(-1,4)
        report['trace_count']=len(trace)
        report['trace_order_sha256']=hashlib.sha256(trace[:,[0,1,3]].astype('<i8').tobytes()).hexdigest()
    report['max_krylov']=int(trace[:,2].max())
    report['status']='exporting'
    if sampler:sampler.set_phase('export')
    agree(save)
    if not args.no_export:
        if native:agree(lambda:native.write_final(folder/'final'))
        else:
            def export():
                dest=folder/'final';dest.mkdir(exist_ok=True)
                for site in range(cfg.n_sites):
                    bank=np.stack([np.asarray(job.latest_mps.msmps[a][site].array) for a in owned])
                    np.savez_compressed(dest/('site%04d.npz'%site),tensor=bank,owned=np.asarray(owned))
            agree(export)
    report['status']='completed'
    if sampler:report['memory']=sampler.close()
    agree(save);comm.Barrier()
except Exception as error:
    report.update(status='failed',error=repr(error));save()
    if sampler:sampler.close()
    raise
