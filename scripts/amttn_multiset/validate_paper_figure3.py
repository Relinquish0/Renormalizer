"""Validate fresh 1/2/4 GPU paper-model trajectories and complete MPS states."""
import argparse,json
from pathlib import Path
import numpy as np
import opt_einsum as oe
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--cpu',action='store_true')
p.add_argument('--counts',nargs='+',type=int,choices=[1,2,4],default=[1,2,4]);args=p.parse_args()
if args.cpu:xp=np
else:import cupy as xp
cases={};errors=[]
def reports(mode,count):
    folder=args.directory/('%s-g%d'%(mode,count))
    rows=[json.loads((folder/('rank%d/report.json'%r)).read_text()) for r in range(count)]
    return folder,rows
for count in args.counts:
    entries={mode:reports(mode,count) for mode in ['python','cpp']}
    for mode,(folder,rows) in entries.items():
        if any(r['status']!='completed' for r in rows):errors.append('%s/%d incomplete'%(mode,count))
        root=rows[0];n=root['N']
        if sorted(a for row in rows for a in row['owned'])!=list(range(n)):errors.append('ownership')
        if not args.cpu and len({r['gpu_bus'] for r in rows})!=count:errors.append('GPU binding')
        if any(row['trace_order_sha256']!=root['trace_order_sha256'] for row in rows):errors.append('intra-run trace')
        if root['trace_count']!=(4*n-2)*root['steps']:errors.append('incomplete MPS sweep')
        if not np.allclose(np.asarray(root['population']).sum(axis=1),1,atol=1e-8,rtol=0):errors.append('norm')
    py=entries['python'][1][0];cpp=entries['cpp'][1][0]
    for key in ['side','N','D','chi','J','omega','g','dt','steps','decomposition','krylov_initial_block',
                'krylov_growth_block','rtol','atol','startup_substeps','observables','profile','trace_order_sha256']:
        if py[key]!=cpp[key]:errors.append('metadata '+key)
    hashes=lambda rows:{k:v for row in rows for k,v in row['initial_tensor_hashes'].items()}
    if hashes(entries['python'][1])!=hashes(entries['cpp'][1]):errors.append('initial tensor mismatch')
    difference=float(np.max(np.abs(np.asarray(py['population'])-cpp['population'])))
    if not np.allclose(py['population'],cpp['population'],rtol=1e-6,atol=1e-8):errors.append('occupations')
    def load(folder,site):
        bank=None
        for rank in range(count):
            with np.load(folder/('rank%d/final/site%04d.npz'%(rank,site))) as z:
                a=z['tensor'];owned=z['owned']
                if bank is None:bank=np.empty((n,)+a.shape[1:],dtype=complex)
                bank[owned]=a
        return xp.asarray(bank)
    def overlap(left,right):
        env=xp.ones((n,1,1),dtype=complex)
        for site in range(n):
            a=load(left,site);b=load(right,site).conj()
            env=oe.contract(env,[0,1,2],a,[0,1,3,4],b,[0,2,3,5],[0,4,5],optimize='optimal')
        value=env.sum();return complex(value if args.cpu else xp.asnumpy(value))
    left=entries['python'][0];right=entries['cpp'][0]
    aa=overlap(left,left);bb=overlap(right,right);ab=overlap(left,right)
    distance2=float(aa.real+bb.real-2*ab.real)
    if abs(distance2)>1e-12 or abs(aa.real-1)>1e-8 or abs(bb.real-1)>1e-8:errors.append('full-state overlap')
    stats={}
    for mode,(_,rows) in entries.items():
        stats[mode]=dict(workload_seconds=max(v['workload_seconds'] for v in rows),
            mean_step_seconds=max(v['workload_seconds'] for v in rows)/py['steps'],
            highest_device_sample_peak_gib=None if args.cpu else max(v['memory']['phases']['evolution']['device_peak_bytes'][0] for v in rows)/1024**3,
            highest_process_sample_peak_gib=None if args.cpu else max(v['memory']['phases']['evolution']['process_peak_bytes'][0] for v in rows)/1024**3,
            highest_evolution_host_rss_sample_gib=None if args.cpu else max(v['memory']['phases']['evolution']['host_rss_sample_peak_bytes'] for v in rows)/1024**3)
    cases[str(count)]=dict(population_max_abs=difference,state_distance=float(np.sqrt(max(0.,distance2))),
        distance2_before_clipping=distance2,norms=[aa.real,bb.real],overlap=[ab.real,ab.imag],stats=stats,
        initial_hashes=hashes(entries['python'][1]),gpu=py['gpu'],N=n,D=py['D'],chi=py['chi'],steps=py['steps'])
if len(cases)>1:
    first=next(iter(cases.values()))['initial_hashes']
    if any(v['initial_hashes']!=first for v in cases.values()):errors.append('initial tensor basis differs across GPU counts')
result=dict(passed=not errors,errors=errors,cases=cases)
(args.directory/'comparison.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if errors:raise RuntimeError(errors)
