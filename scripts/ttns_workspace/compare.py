"""Four-way matched-policy validation, also accepting a native ablation."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('directory',type=Path)
p.add_argument('--modes',nargs='+',default=['python','upstream','baseline','native','pyttn'])
args=p.parse_args()
records={m:json.loads(next(args.directory.glob(m+'-gpu-chi*.json')).read_text()) for m in args.modes}
reference=records[args.modes[0]]
comparisons={}
for mode,value in records.items():
    for key in ['chi','steps','dt','node','gpu','gpu_bus','cpu','cpu_affinity',
                'initial_sha256','model_sha256','matched_policy_sha256','driver_sha256',
                'observe_every_step','sweep_sha256','solves','policy_sha256']:
        assert value[key]==reference[key], (mode,key)
    assert value['status']=='completed' and value['solves']==198*value['steps']
    a,b=np.array(reference['population']),np.array(value['population'])
    assert a.shape==b.shape==(value['steps']+1,25)
    passed=bool(np.isfinite(b).all() and np.allclose(a,b,rtol=1e-6,atol=1e-8)
                and np.max(np.abs(b.sum(axis=1)-1))<1e-10)
    comparisons[mode]=dict(passed=passed,population_max_abs=float(np.max(np.abs(a-b))))
    if mode in ['native','baseline']:
        assert value['python_numeric_guard'] and value['executed_native_steps']==value['steps']
        assert value['binary_sha256']=='75f3d42778881fa096bff0baad52c0fc505d36567beb4186385791ca6e19c125'
        assert len(value['explicit_native_transfers'])==value['steps']
        assert all(t['h2d_bytes']==0 and t['d2h_bytes']==784 for t in value['explicit_native_transfers'])
        assert len(value['snapshot_seconds'])==1  # Final verification, outside timing.
        assert len(value['observation_transfers'])==value['steps']+1
        assert all(t==dict(h2d_bytes=0,d2h_bytes=10000) for t in value['observation_transfers'])
    if mode=='upstream':
        assert value['upstream_commit']=='3507afde83fd6f408c1c2198aad4dfe455d88312'
    if mode=='pyttn':
        assert value['pyttn_binary_sha256']=='10269ecbf8bffaaa4cc8734f423d7e4e1b819366273dc36acfc73e22c5ab375b'
summary=dict(chi=reference['chi'],steps=reference['steps'],comparisons=comparisons,
             passed=all(c['passed'] for c in comparisons.values()),
             workload_seconds={m:r['workload_seconds'] for m,r in records.items()},
             evolution_seconds={m:r['total_evolution_seconds'] for m,r in records.items()},
             versions={m:r['versions'] for m,r in records.items()},
             hardware={k:reference[k] for k in ['node','gpu','gpu_bus','cpu_affinity']})
(args.directory/'comparison.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
assert summary['passed']
