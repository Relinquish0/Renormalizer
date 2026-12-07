"""Validate full trajectories and full wavefunctions before timing comparison."""
import argparse,json
from pathlib import Path
import numpy as np
import cupy as cp
import opt_einsum as oe

p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--initial',type=Path,required=True)
p.add_argument('--small',action='store_true');args=p.parse_args()
one=json.loads((args.directory/'1gpu.json').read_text())
four_file=args.directory/'4gpu-device.json'
if not four_file.exists() or json.loads(four_file.read_text())['status']!='completed':four_file=args.directory/'4gpu-managed.json'
four=json.loads(four_file.read_text());errors=[]
def check(condition,description):
    if not condition:errors.append(description)
check(one['status']==four['status']=='completed','Incomplete trajectories')
keys=['chi','N','D','g','J','dt','steps','node','cpu','affinity','dtype','policy','initial_sha256',
      'driver_sha256','model_sha256','facade_sha256','binary_sha256','sampler_sha256','convergence','peer_transport',
      'trace_order_sha256','solves','sweeps','python_numeric_guard','versions','svd','cuda_driver','cuda_runtime']
for key in keys:check(one.get(key)==four.get(key),'Metadata mismatch: '+key)
check(one['gpu_bus'][0]==four['gpu_bus'][0],'Different primary GPU')
check(one.get('gpu_family')==four.get('gpu_family'),'Different GPU family')
check(len(four['gpu_bus'])==len(set(four['gpu_bus']))==4,'Four distinct GPUs required')
check(one['gpus']==1 and four['gpus']==4,'GPU count mismatch')
spec=json.loads((args.initial/'metadata.json').read_text());nodes=spec['nodes'];n=spec['N']
stats={}
for name,value in [('one',one),('four',four)]:
    pop=np.asarray(value['population']);reference=np.asarray(one['population'])
    check(pop.shape==reference.shape==(one['steps']+1,n),name+': trajectory shape')
    check(np.isfinite(pop).all() and np.max(np.abs(pop.sum(axis=1)-1))<1e-8,name+': norm/finiteness')
    check(np.allclose(pop,reference,rtol=1e-6,atol=1e-8),name+': populations')
    check(np.allclose(value['rmsd'],one['rmsd'],rtol=1e-6,atol=1e-8),name+': RMSD')
    memory=value['memory'];phase=memory['phases']['evolution']
    check(phase['samples']>0 and memory['error_count']==0,name+': NVML sampling errors')
    check(all(x>0 for x in phase['process_peak_bytes']),name+': unused GPU')
    check(len(value['affinity'])==1,name+': CPU affinity')
    stats[name]=dict(population_max_abs=float(np.max(np.abs(pop-reference))),
        rmsd_max_abs=float(np.max(np.abs(np.asarray(value['rmsd'])-one['rmsd']))),
        norm_max_drift=float(np.max(np.abs(pop.sum(axis=1)-1))),
        per_gpu_sample_peak_bytes=phase['device_peak_bytes'],
        aggregate_sample_peak_bytes=phase['aggregate_device_sample_peak_bytes'],
        core_per_gpu_peak_allocated_bytes=[v['peak_live_bytes'] for v in value['per_gpu_context_stats']],
        host_peak_rss_bytes=value['host_peak_rss_bytes'],allocation_policy=value['allocation_policy'])
check(sum(v['peer_bytes'] for v in four['per_gpu_context_stats'])>0,'No cross-GPU exchange observed')
if errors:
    (args.directory/'comparison.json').write_text(json.dumps(dict(passed=False,errors=errors,comparisons=stats),indent=2))
    raise RuntimeError(errors)

def overlap(left,right):
    env={}
    for item in reversed(nodes):
        i=item['id'];x=cp.asarray(np.load(left/('node_%d.npy'%i),mmap_mode='r'))
        y=cp.asarray(np.load(right/('node_%d.npy'%i),mmap_mode='r')).conj()
        nc=len(item['children']);lx=list(range(x.ndim));ly=[0]+list(range(x.ndim,2*x.ndim-1))
        for axis in range(1+nc,x.ndim-1):ly[axis]=lx[axis]
        values=[x,lx,y,ly]
        for axis,child in enumerate(item['children']):values.extend([env.pop(child),[0,lx[1+axis],ly[1+axis]]])
        values.append([0,lx[-1],ly[-1]]);env[i]=oe.contract(*values,optimize='optimal')
    return cp.asnumpy(env[0]).ravel().sum()
left=args.directory/'1gpu.final';right=four_file.with_suffix('.final')
aa=overlap(left,left);bb=overlap(right,right);ab=overlap(left,right)
distance2=float(aa.real+bb.real-2*ab.real)
state=dict(reference_norm_squared=float(aa.real),candidate_norm_squared=float(bb.real),
           overlap=[float(ab.real),float(ab.imag)],distance2_before_clipping=distance2,
           state_distance=float(np.sqrt(max(0.,distance2))),tolerance=1e-6)
check(abs(distance2)<=1e-12 and abs(aa.real-1)<1e-8 and abs(bb.real-1)<1e-8,'Full-state overlap')
if args.small:
    from scipy.linalg import expm
    assert n==4 and spec['D']==2
    def dense(path):
        env={};leaves=[v['id'] for v in nodes if not v['children']]
        for item in reversed(nodes):
            bank=np.load(path/('node_%d.npy'%item['id']))
            if not item['children']:
                env[item['id']]=(bank,[0,1+leaves.index(item['id']),n+1+item['id']]);continue
            bank=np.squeeze(bank,-2);labels=[0]+[n+1+c for c in item['children']]+[n+1+item['id']]
            values=[bank,labels];physical=[]
            for c in item['children']:
                child,clabels=env.pop(c);values.extend([child,clabels]);physical+=clabels[1:-1]
            output=[0]+physical+[n+1+item['id']];env[item['id']]=(oe.contract(*values,output,optimize='optimal'),output)
        return env[0][0].reshape(-1)
    eye=np.eye(2);number=np.diag([0.,1.]);x=np.array([[0.,1.],[1.,0.]])
    def kron(parts):
        value=np.ones((1,1))
        for part in parts:value=np.kron(value,part)
        return value
    bath=sum(kron([number if i==j else eye for j in range(n)]) for i in range(n));h=np.kron(np.eye(n),bath)
    for i in range(n):
        h[i*16:(i+1)*16,i*16:(i+1)*16]+=spec['g']*kron([x if i==j else eye for j in range(n)])
        if i+1<n:h[i*16:(i+1)*16,(i+1)*16:(i+2)*16]=h[(i+1)*16:(i+2)*16,i*16:(i+1)*16]=spec['J']*np.eye(16)
    initial=np.zeros(64,complex);initial[32]=1
    exact=expm(-1j*one['steps']*one['dt']*h)@initial
    for name,path in [('one',left),('four',right)]:
        error=float(np.linalg.norm(dense(path)-exact));stats[name]['dense_expm_error']=error
        check(error<1e-8,name+': dense exponential')
result=dict(passed=not errors,errors=errors,chi=one['chi'],steps=one['steps'],comparisons=stats,state=state,
    files=dict(one='1gpu.json',four=four_file.name),
    workload_seconds=dict(one=one['workload_seconds'],four=four['workload_seconds']),
    speedup=one['workload_seconds']/four['workload_seconds'])
(args.directory/'comparison.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if errors:raise RuntimeError(errors)
