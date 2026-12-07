"""Matched one/four MPI-rank host-stored sweeps; physical work stays in C++."""
import argparse,gc,hashlib,json,os,resource,socket
from pathlib import Path
from time import perf_counter

p=argparse.ArgumentParser();p.add_argument('--engine',type=Path,required=True)
p.add_argument('--repo',type=Path,required=True);p.add_argument('--initial-root',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);p.add_argument('--chi',type=int,required=True)
p.add_argument('--steps',type=int,default=5);p.add_argument('--device',choices=['cpu','gpu'],default='gpu')
p.add_argument('--n',type=int,default=25);p.add_argument('--d',type=int,default=128)
p.add_argument('--svd-workers',type=int,default=4)
args=p.parse_args()
local_rank=int(os.environ.get('OMPI_COMM_WORLD_LOCAL_RANK','0'))
if args.device=='gpu':
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    slot=0 if len(visible)==1 else local_rank
    if slot>=len(visible) or not visible[slot]:raise RuntimeError('One distinct allocated GPU is required per MPI rank')
    os.environ['CUDA_VISIBLE_DEVICES']=visible[slot];os.environ['RENO_GPU']='0'
else:os.environ['CUDA_VISIBLE_DEVICES']=''
cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpus[local_rank%len(cpus)]})
from mpi_loader import load
core,facade=load(args.engine,args.repo);rank,size=facade.initialize()
import numpy as np
import model
from gpu_memory_sampler import GpuMemorySampler
folder=args.initial_root/('initial-n%d-d%d-chi%d'%(args.n,args.d,args.chi))
spec=model.load_spec(folder)
placement=[a*size//args.n for a in range(args.n)]
mine={a for a,r in enumerate(placement) if r==rank}
args.output.mkdir(parents=True,exist_ok=True);file=args.output/('rank%d.json'%rank)
sampler=None
report=dict(status='setup',rank=rank,ranks=size,mode='native-mpi-host',chi=args.chi,N=args.n,D=args.d,
    g=spec['g'],J=spec['J'],dt=spec['dt'],steps=args.steps,job=os.environ['SLURM_JOB_ID'],node=socket.gethostname(),
    dtype='complex128',allocation_policy='device',state_storage='owned-host',environment_storage='owned-host',
    initial_sha256=model.digest(folder/'metadata.json'),engine_sha256=model.digest(args.engine),
    driver_sha256=model.digest(__file__),model_sha256=model.digest(model.__file__),
    affinity=sorted(os.sched_getaffinity(0)),placement=placement,owned_sets=sorted(mine),
    policy='python-ms-svd-v2',svd='thin gesvd O/S on GPU; gesdd on CPU',svd_workers=args.svd_workers,
    convergence=dict(kind='global-python-dynamic-allclose',rtol=1e-8,atol=1e-10,breakdown='100*n_global*eps'),
    startup='ten logarithmic substeps at first physical step',sweeps=0,population=[],rmsd=[],
    evolution_seconds=[],observation_seconds=[],output_seconds=[])
if args.device=='gpu':
    import cupy as cp
    device=cp.cuda.Device(0);props=cp.cuda.runtime.getDeviceProperties(0)
    report.update(gpu=props['name'].decode(),gpu_bus=device.pci_bus_id,gpu_capacity_bytes=int(props['totalGlobalMem']))
    sampler=GpuMemorySampler([device.pci_bus_id])
def save():
    if sampler:report['memory']=sampler.snapshot()
    report['host_peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    file.write_text(json.dumps(report,indent=2))
def checked(work):
    message=''
    try:work()
    except Exception as error:message=repr(error)
    core.mpi_agree_error(message)
try:
    start=perf_counter();state=operator=None
    def build():
        global state,operator
        state,operator=model.build_reno(folder,spec,owned_sets=mine)
        for a in mine:
            for node in state.ttns_list[a].node_list:
                base=node.tensor
                while isinstance(base.base,np.ndarray):base=base.base
                if base.nbytes>node.tensor.nbytes*len(mine):
                    raise RuntimeError('Owned state view retains non-owned numeric storage')
    checked(build)
    native=facade.NativeMpiMsTtns.from_python(state,operator,device=0 if args.device=='gpu' else -1,svd_workers=args.svd_workers)
    state=operator=None;gc.collect()
    if args.device=='gpu':cp.get_default_memory_pool().free_all_blocks()
    native.compute_context.synchronize();core.mpi_barrier();report['setup_seconds']=perf_counter()-start
    # A numerical fallback would raise, rather than quietly execute Python.
    from renormalizer.tn import multiset_time_evolution as ev
    def forbidden(*a,**kw):raise RuntimeError('Python numerical fallback in native MPI sweep')
    for name in ['expm_krylov','evolve_0site','evolve_1site','_tdvp_ps_forward','_tdvp_ps_backward']:setattr(ev,name,forbidden)
    if args.device=='gpu':cp.linalg.svd=forbidden
    report['python_numeric_guard']=True
    pop=native.populations();np.testing.assert_allclose(pop,np.eye(args.n)[args.n//2],atol=1e-12)
    report['population'].append(pop.tolist());report['rmsd'].append(0.)
    report['status']='evolving'
    if sampler:sampler.set_phase('evolution')
    checked(save);core.mpi_barrier();start=perf_counter()
    for step in range(1,args.steps+1):
        t0=perf_counter()
        for dt in model.physical_substeps(step):native.step(dt);report['sweeps']+=1
        native.compute_context.synchronize();gc.collect();report['evolution_seconds'].append(perf_counter()-t0)
        t0=perf_counter();pop=native.populations();report['observation_seconds'].append(perf_counter()-t0)
        checked(lambda:np.testing.assert_allclose(pop.sum(),1.,atol=1e-8,rtol=0))
        report['population'].append(pop.tolist());report['rmsd'].append(float(np.sqrt(np.dot((np.arange(args.n)-args.n//2)**2,pop))))
        t0=perf_counter()
        def output():
            if step%20==0 or step==args.steps:
                import h5py
                with h5py.File(args.output/('rank%d.h5'%rank),'w') as f:
                    f['population']=report['population'];f['RMSD']=report['rmsd'];f['t']=np.arange(step+1)*spec['dt']
        checked(output);report['output_seconds'].append(perf_counter()-t0)
        report['max_krylov']=int(native.trace[:,2].max());checked(save)
        if rank==0:print('MPI',size,'chi',args.chi,'step',step,'seconds',report['evolution_seconds'][-1],flush=True)
    core.mpi_barrier();report['workload_seconds']=perf_counter()-start
    report['compute_context_stats']=native.compute_context.stats;report['host_context_stats']=native.host_context.stats
    report['basis_peak_capacity_bytes']=native.state.basis_peak_bytes
    report['local_vector_peak_capacity_bytes']=native.state.local_vector_peak_bytes
    report['staged_constants_peak_capacity_bytes']=native.state.staged_constants_peak_bytes
    report['mpi_sent_bytes']=native.state.halo_sent_bytes;report['mpi_received_bytes']=native.state.halo_received_bytes
    trace=native.trace;report['trace_order_sha256']=hashlib.sha256(trace[:,[0,1,3]].astype('<i4').tobytes()).hexdigest()
    report['solves']=len(trace);report['status']='exporting'
    if sampler:sampler.set_phase('export')
    checked(save);start_export=perf_counter()
    def export():
        directory=args.output/'final';directory.mkdir(exist_ok=True)
        for index,array in native.owned_arrays():
            node,a=divmod(index,args.n)
            np.savez_compressed(directory/('node%d-set%d.npz'%(node,a)),tensor=array)
    checked(export);report['export_seconds']=perf_counter()-start_export
    report['status']='completed'
    if sampler:report['memory']=sampler.close()
    checked(save);core.mpi_barrier()
except Exception as error:
    report.update(status='failed',error=repr(error));save()
    if sampler:sampler.close()
    raise
