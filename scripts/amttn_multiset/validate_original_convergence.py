"""Trajectory and full Multiset-wavefunction checks outside performance timing."""
import argparse,json
from pathlib import Path
import numpy as np
try:
    import cupy as cp
except ImportError:
    cp=None
import opt_einsum as oe

p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--initial',type=Path,required=True)
p.add_argument('--small',action='store_true');p.add_argument('--cpu',action='store_true');args=p.parse_args()
xp=np if args.cpu else cp
if xp is None:raise RuntimeError('CuPy is required for GPU overlap checks')
spec=json.loads((args.initial/'metadata.json').read_text());nodes=spec['nodes'];n=spec['N']
records={m:json.loads(next(args.directory.glob(m+'-n*-chi*.json')).read_text()) for m in ['python','native','pyttn']}
reference=records['python'];checks={}
if 'V100' in records['pyttn']['gpu']:
    assert records['pyttn']['pyttn_grouped_gemm_limits']['max_work']==0
keys=['chi','N','D','g','J','dt','steps','node','gpu','gpu_bus','cpu','affinity','policy',
      'initial_metadata_sha256','driver_sha256','model_sha256','policy_sha256',
      'python_krylov_sha256','sweeps','freeze_saturated_nodes','allocation_policy',
      'device','dtype','adaptive','set_freezing','cupy_accelerators','paper_J','hopping_coefficient','versions']
for mode,value in records.items():
    assert value['status']=='completed',(mode,value['status'])
    for key in keys:assert value[key]==reference[key],(mode,key)
    if value['allocation_policy']=='managed fallback':
        assert value['managed_interposer']['failures']==0,(mode,value['managed_interposer'])
        if mode in ['native','pyttn']:assert value['managed_interposer']['allocations']>0
        else:assert value['managed_cupy_pool_bytes']>0
    a,b=np.array(reference['population']),np.array(value['population'])
    assert a.shape==b.shape==(reference['steps']+1,n)
    assert np.isfinite(b).all() and np.allclose(a,b,rtol=1e-6,atol=1e-8)
    assert np.max(np.abs(b.sum(axis=1)-1))<1e-8
    checks[mode]=dict(population_max_abs=float(np.max(np.abs(a-b))),
                      rmsd_max_abs=float(np.max(np.abs(np.array(reference['rmsd'])-value['rmsd']))))
assert records['native']['python_numeric_guard']
assert records['native']['convergence']==records['python']['convergence']
assert records['python']['convergence']['kind']=='python-dynamic-allclose'
assert records['pyttn']['convergence']['kind']=='pyttn-original-adaptive-expmv'
assert len(records['pyttn']['pyttn_pristine_numerical_sources'])==2
assert records['pyttn']['pyttn_matched_helper_linked'] is False
assert records['native']['sweep_sha256']==reference['sweep_sha256']
assert records['native']['solves']==reference['solves']
assert records['native']['native_steps']==reference['steps']+9
assert reference['device']==('cpu' if args.cpu else 'gpu')
assert all(t==dict(h2d_bytes=0,d2h_bytes=0 if args.cpu else 8*n) for t in records['native']['observation_transfers'])

def folder(mode):return next(args.directory.glob(mode+'-n*-chi*.final'))

def overlap(left,right):
    env={}
    for item in reversed(nodes):
        i=item['id'];x=xp.asarray(np.load(left/('node_%d.npy'%i),mmap_mode='r'))
        y=xp.asarray(np.load(right/('node_%d.npy'%i),mmap_mode='r')).conj()
        nc=len(item['children']);lx=list(range(x.ndim));ly=[0]+list(range(x.ndim,2*x.ndim-1))
        for axis in range(1+nc,x.ndim-1):ly[axis]=lx[axis]
        values=[x,lx,y,ly]
        for axis,child in enumerate(item['children']):values.extend([env.pop(child),[0,lx[1+axis],ly[1+axis]]])
        values.append([0,lx[-1],ly[-1]])
        env[i]=oe.contract(*values,optimize='optimal')
    return np.array(env[0] if args.cpu else cp.asnumpy(env[0])).ravel()

left=folder('python');aa=overlap(left,left).sum()
for mode in ['native','pyttn']:
    right=folder(mode);bb=overlap(right,right).sum();ab=overlap(left,right).sum()
    distance2=float(aa.real+bb.real-2*ab.real)
    result=dict(reference_norm_squared=float(aa.real),candidate_norm_squared=float(bb.real),
                overlap=[float(ab.real),float(ab.imag)],distance2_before_clipping=distance2,
                state_distance=float(np.sqrt(max(0.,distance2))),state_distance_atol=1e-6,
                passed=bool(abs(distance2)<=1e-12 and abs(aa.real-1)<1e-8 and abs(bb.real-1)<1e-8))
    checks[mode]['state']=result;assert result['passed'],(mode,result)

if args.small:
    from scipy.linalg import expm
    assert n<=4 and spec['D']==2
    def dense(path):
        env={};leaves=[v['id'] for v in nodes if not v['children']]
        for item in reversed(nodes):
            bank=np.load(path/('node_%d.npy'%item['id']))
            if not item['children']:
                env[item['id']]=(bank,[0,1+leaves.index(item['id']),n+1+item['id']]);continue
            bank=np.squeeze(bank,-2)
            labels=[0]+[n+1+c for c in item['children']]+[n+1+item['id']]
            values=[bank,labels];physical=[]
            for c in item['children']:
                child,clabels=env.pop(c);values.extend([child,clabels]);physical+=clabels[1:-1]
            output=[0]+physical+[n+1+item['id']]
            env[item['id']]=(oe.contract(*values,output,optimize='optimal'),output)
        return env[0][0].reshape(-1)
    eye=np.eye(2);number=np.diag([0.,1.]);x=np.array([[0.,1.],[1.,0.]])
    def kron(parts):
        result=np.ones((1,1))
        for part in parts:result=np.kron(result,part)
        return result
    bath=sum(kron([number if i==j else eye for j in range(n)]) for i in range(n))
    h=np.kron(np.eye(n),bath);dim=2**n
    for i in range(n):
        h[i*dim:(i+1)*dim,i*dim:(i+1)*dim]+=spec['g']*kron([x if i==j else eye for j in range(n)])
        if i+1<n:
            h[i*dim:(i+1)*dim,(i+1)*dim:(i+2)*dim]=spec['J']*np.eye(dim)
            h[(i+1)*dim:(i+2)*dim,i*dim:(i+1)*dim]=spec['J']*np.eye(dim)
    initial=np.zeros(n*dim,complex);initial[(n//2)*dim]=1
    exact=expm(-1j*reference['steps']*reference['dt']*h)@initial
    for mode in records:
        error=float(np.linalg.norm(dense(folder(mode))-exact));checks[mode]['dense_expm_error']=error
        assert error<1e-8,(mode,error)

summary=dict(passed=True,chi=reference['chi'],steps=reference['steps'],comparisons=checks,
             convergence={m:r['convergence'] for m,r in records.items()},
             workload_seconds={m:r['workload_seconds'] for m,r in records.items()},
             note='Whole-state distance uses overlap subtraction and has a cancellation floor.')
(args.directory/'comparison.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
