"""Collect accepted four-way jobs; retain versions and native transfer counters."""
import argparse,csv,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('root',type=Path); p.add_argument('jobs',nargs='+',type=int)
p.add_argument('--repeat-jobs',nargs='*',type=int,default=[])
args=p.parse_args(); rows=[]; binaries=set()
for job in args.jobs:
    folder=args.root/'results'/str(job)
    check=json.loads((folder/'comparison.json').read_text())
    assert check['passed'] and check['steps']==20
    chi=check['chi']; row=dict(chi=chi,job=job)
    for mode in ['python','upstream','native','pyttn','baseline']:
        raw=json.loads((folder/('%s-gpu-chi%d.json'%(mode,chi))).read_text())
        row[mode+'_workload_seconds']=raw['workload_seconds']
        row[mode+'_evolution_seconds']=raw['total_evolution_seconds']
        row[mode+'_observation_seconds']=raw['total_observation_seconds']
        row[mode+'_population_max_abs']=check['comparisons'][mode]['population_max_abs']
        if mode!='python':
            state=json.loads((folder/('state-comparison-'+mode+'.json')).read_text())
            assert state['passed']; row[mode+'_state_distance']=state['state_distance']
        if mode in ['native','baseline']:
            binaries.add(raw['binary_sha256'])
            assert raw['reuse_workspace']==raw['strided_gemm']==(mode=='native')
            row[mode+'_allocations_after_first']=sum(t['system_allocations'] for t in raw['explicit_native_transfers'][1:])
            row[mode+'_frees_after_first']=sum(t['system_frees'] for t in raw['explicit_native_transfers'][1:])
            row[mode+'_pack_bytes_after_first']=sum(t['pack_bytes'] for t in raw['explicit_native_transfers'][1:])
            row[mode+'_peak_live_bytes']=raw['context_stats']['peak_live_bytes']
    for mode in ['python','upstream','pyttn','baseline']:
        row['native_speedup_vs_'+mode]=row[mode+'_workload_seconds']/row['native_workload_seconds']
    rows.append(row)
assert len(binaries)==1
rows.sort(key=lambda r:(r['chi'],r['job']))
(args.root/'summary.json').write_text(json.dumps(rows,indent=2))
with (args.root/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
paths=[v for job in args.jobs+args.repeat_jobs for v in (args.root/'results'/str(job)).rglob('*')
       if v.is_file() and v.suffix in ['.json','.trace']]
paths += [args.root/'summary.json',args.root/'summary.csv']+list(args.root.glob('*.py'))+list(args.root.glob('*.sh'))
for pattern in ['repeats512.*','ttns_workspace_fourway.*','*-packages.json','*-commit.txt','*-tracked-diff.txt',
                '*-libraries.txt','build-final.log','test-final.log','full*.log','validation*.log','repeat512-*.log',
                'source-final.tar']:
    paths += list(args.root.glob(pattern))
paths += list((args.root/'profile').glob('chi512-baseline-523597-api.csv'))
paths += list((args.root/'profile').glob('chi512-optimized-523607-api.csv'))
(args.root/'manifest.json').write_text(json.dumps({str(v.relative_to(args.root)):hashlib.sha256(v.read_bytes()).hexdigest()
                                                for v in paths},indent=2))
print(json.dumps(rows,indent=2))
