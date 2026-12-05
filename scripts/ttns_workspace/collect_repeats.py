"""Report paired chi=512 timings without mixing their hardware denominators."""
import argparse,csv,hashlib,json
from pathlib import Path
import statistics
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('jobs',type=int,nargs='+')
args=p.parse_args();rows=[]
for job in args.jobs:
    d=args.root/'results'/str(job)
    check=json.loads((d/'comparison.json').read_text());assert check['passed'] and check['chi']==512 and check['steps']==20
    state=json.loads((d/'state-comparison-native.json').read_text());assert state['passed']
    a=json.loads((d/'native-gpu-chi512.json').read_text())
    b=json.loads((d/'pyttn-gpu-chi512.json').read_text())
    assert a['binary_sha256']=='75f3d42778881fa096bff0baad52c0fc505d36567beb4186385791ca6e19c125'
    assert a['reuse_workspace'] and a['strided_gemm']
    rows.append(dict(job=job,gpu_bus=a['gpu_bus'],cpu_affinity=a['cpu_affinity'],
        state_reference='python' if 'python' in check['comparisons'] else 'pyttn',
        native_seconds=a['workload_seconds'],pyttn_seconds=b['workload_seconds'],
        speedup=b['workload_seconds']/a['workload_seconds'],state_distance=state['state_distance']))
ratios=[r['speedup'] for r in rows]
result=dict(runs=rows,median_speedup=statistics.median(ratios),min_speedup=min(ratios),max_speedup=max(ratios),
            note='Each ratio is paired within one allocation; three observations do not establish a precise confidence interval.')
(args.root/'repeats512.json').write_text(json.dumps(result,indent=2))
with (args.root/'repeats512.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(result,indent=2))
