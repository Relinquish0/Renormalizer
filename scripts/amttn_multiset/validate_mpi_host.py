"""Whole-wavefunction and trajectory checks for matched MPI-host controls."""
import argparse,json
from pathlib import Path
import numpy as np
import opt_einsum as oe
p=argparse.ArgumentParser();p.add_argument('directory',type=Path)
p.add_argument('--initial',type=Path,required=True);p.add_argument('--cpu',action='store_true')
p.add_argument('--four-ranks',type=int,choices=[2,4],default=4)
p.add_argument('--resident',type=Path);args=p.parse_args()
if args.cpu:xp=np
else:
    import cupy as xp
spec=json.loads((args.initial/'metadata.json').read_text());nodes=spec['nodes'];n=spec['N']
errors=[];runs={};stats={}
for name,count in [('one',1),('four',args.four_ranks)]:
    folder=args.directory/name
    values=[json.loads((folder/('rank%d.json'%r)).read_text()) for r in range(count)]
    root=values[0];runs[name]=(folder,values)
    if any(v['status']!='completed' or v['ranks']!=count for v in values):errors.append(name+': incomplete')
    if sorted(a for v in values for a in v['owned_sets'])!=list(range(n)):errors.append(name+': ownership')
    if not args.cpu and len({v['gpu_bus'] for v in values})!=count:errors.append(name+': MPI ranks share a physical GPU')
    for value in values:
        if not value.get('python_numeric_guard'):errors.append(name+': Python numerical guard')
        if value['trace_order_sha256']!=root['trace_order_sha256']:errors.append(name+': trace agreement')
        pop=np.asarray(value['population'])
        if pop.shape!=(root['steps']+1,n) or not np.isfinite(pop).all():errors.append(name+': trajectory shape/finiteness')
        if np.max(np.abs(pop.sum(axis=1)-1))>1e-8:errors.append(name+': norm')
        if not args.cpu and value['memory']['error_count']:errors.append(name+': NVML sampling')
    peak=lambda key:max(v['memory']['phases']['evolution'][key][0] for v in values)/1024**3
    stats[name]=dict(workload_seconds=max(v['workload_seconds'] for v in values),
        evolution_seconds=max(sum(v['evolution_seconds']) for v in values),
        highest_process_sample_peak_gib=None if args.cpu else peak('process_peak_bytes'),
        highest_device_sample_peak_gib=None if args.cpu else peak('device_peak_bytes'),
        host_rss_peak_gib_per_rank=[v['host_peak_rss_bytes']/1024**3 for v in values],
        basis_capacity_peak_gib_per_rank=[v['basis_peak_capacity_bytes']/1024**3 for v in values])
one=runs['one'][1][0];four=runs['four'][1][0]
for key in ['chi','N','D','g','J','dt','steps','dtype','policy','svd','svd_workers','convergence','startup',
            'initial_sha256','engine_sha256','driver_sha256','model_sha256','sweeps','solves','trace_order_sha256']:
    if one[key]!=four[key]:errors.append('metadata mismatch: '+key)
delta=float(np.max(np.abs(np.asarray(one['population'])-four['population'])))
if not np.allclose(one['population'],four['population'],rtol=1e-6,atol=1e-8):errors.append('MPI populations')
if not np.allclose(one['rmsd'],four['rmsd'],rtol=1e-6,atol=1e-8):errors.append('MPI RMSD')

def load(folder,node,resident=False):
    if resident:return xp.asarray(np.load(folder/('node_%d.npy'%node),mmap_mode='r'))
    bank=[]
    for a in range(n):
        with np.load(folder/('node%d-set%d.npz'%(node,a))) as file:bank.append(file['tensor'])
    return xp.asarray(np.stack(bank))

def overlap(left,right,left_resident=False,right_resident=False):
    env={}
    for item in reversed(nodes):
        i=item['id'];x=load(left,i,left_resident);y=load(right,i,right_resident).conj()
        nc=len(item['children']);lx=list(range(x.ndim));ly=[0]+list(range(x.ndim,2*x.ndim-1))
        for axis in range(1+nc,x.ndim-1):ly[axis]=lx[axis]
        values=[x,lx,y,ly]
        for axis,child in enumerate(item['children']):values.extend([env.pop(child),[0,lx[1+axis],ly[1+axis]]])
        values.append([0,lx[-1],ly[-1]]);env[i]=oe.contract(*values,optimize='optimal')
    result=env[0].ravel().sum()
    return complex(result if args.cpu else xp.asnumpy(result))

def state_check(left,right,left_resident=False,right_resident=False):
    aa=overlap(left,left,left_resident,left_resident);bb=overlap(right,right,right_resident,right_resident)
    ab=overlap(left,right,left_resident,right_resident);distance2=float(aa.real+bb.real-2*ab.real)
    passed=abs(distance2)<=1e-12 and abs(aa.real-1)<1e-8 and abs(bb.real-1)<1e-8
    return dict(passed=passed,distance2_before_clipping=distance2,state_distance=float(np.sqrt(max(0.,distance2))),
                reference_norm2=aa.real,candidate_norm2=bb.real,overlap=[ab.real,ab.imag],tolerance=1e-6,
                note='Full complex overlap without phase alignment; subtraction has a floating-point floor')

state=state_check(runs['one'][0]/'final',runs['four'][0]/'final')
if not state['passed']:errors.append('MPI full-state overlap')
resident_check=None
if args.resident:
    resident=json.loads(args.resident.read_text())
    if resident['status']!='completed' or resident['steps']!=one['steps']:errors.append('resident trajectory incomplete/mismatched')
    else:
        difference=float(np.max(np.abs(np.asarray(resident['population'])-four['population'])))
        if not np.allclose(resident['population'],four['population'],rtol=1e-6,atol=1e-8):errors.append('resident populations')
        resident_check=state_check(args.resident.with_suffix('.final'),runs['four'][0]/'final',True,False)
        resident_check['population_max_abs']=difference
        if not resident_check['passed']:errors.append('resident full-state overlap')
        phase=resident['memory']['phases']['evolution']
        stats['resident_four']=dict(workload_seconds=resident['workload_seconds'],
            host_rss_peak_gib_per_rank=[resident['host_peak_rss_bytes']/1024**3],
            highest_device_sample_peak_gib=max(phase['device_peak_bytes'])/1024**3,
            highest_process_sample_peak_gib=max(phase['process_peak_bytes'])/1024**3,
            allocation_policy=resident['allocation_policy'])
result=dict(passed=not errors,errors=errors,chi=one['chi'],steps=one['steps'],sweeps=one['sweeps'],
            population_max_abs=delta,state=state,resident_check=resident_check,stats=stats,
            speedup=stats['one']['workload_seconds']/stats['four']['workload_seconds'],
            device_memory_reduction=None if args.cpu else stats['one']['highest_device_sample_peak_gib']/stats['four']['highest_device_sample_peak_gib'])
(args.directory/'comparison.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if errors:raise RuntimeError(errors)
