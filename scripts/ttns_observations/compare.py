"""Validate the three implementations within one hardware allocation."""
import argparse
import json
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('directory', type=Path)
args = parser.parse_args()
records = {mode: json.loads(next(args.directory.glob(mode+'-gpu-chi*.json')).read_text())
           for mode in ['python', 'native', 'pyttn']}
reference = records['python']
comparisons = {}
for mode in ['native', 'pyttn']:
    value = records[mode]
    for key in ['chi', 'steps', 'dt', 'node', 'gpu', 'gpu_bus', 'cpu', 'cpu_affinity',
                'initial_sha256', 'model_sha256', 'matched_policy_sha256', 'driver_sha256',
                'observe_every_step', 'sweep_sha256', 'solves']:
        assert value[key] == reference[key], key
    assert value['status'] == reference['status'] == 'completed'
    assert value['solves'] == 198*value['steps']
    a, b = np.array(reference['population']), np.array(value['population'])
    assert a.shape == b.shape == ((value['steps']+1 if value['observe_every_step'] else 2), 25)
    passed = bool(np.isfinite(a).all() and np.isfinite(b).all()
                  and np.allclose(a, b, rtol=1e-6, atol=1e-8)
                  and max(np.max(np.abs(a.sum(axis=1)-1)), np.max(np.abs(b.sum(axis=1)-1))) < 1e-10)
    comparisons[mode] = dict(numerical_passed=passed, population_max_abs=float(np.max(np.abs(a-b))),
                             population_rmsd=float(np.sqrt(np.mean((a-b)**2))))
native = records['native']
assert native['python_numeric_guard'] and native['executed_native_steps'] == native['steps']
assert native['binary_sha256'] == '19bc1c9d46961888f548049f8fcbefe1776e7d4ed61d6fde41a55c6dceeedeb2'
assert records['pyttn']['pyttn_binary_sha256'] == '10269ecbf8bffaaa4cc8734f423d7e4e1b819366273dc36acfc73e22c5ab375b'
summary = dict(chi=reference['chi'], steps=reference['steps'],
               observe_every_step=reference['observe_every_step'],
               numerical_passed=all(c['numerical_passed'] for c in comparisons.values()),
               comparisons=comparisons,
               evolution_seconds={m: r['total_evolution_seconds'] for m, r in records.items()},
               workload_seconds={m: r['workload_seconds'] for m, r in records.items()},
               native_steps=native['executed_native_steps'], python_numeric_guard=True,
               gpu=reference['gpu'], gpu_bus=reference['gpu_bus'], cpu=reference['cpu'],
               cpu_affinity=reference['cpu_affinity'], driver_sha256=reference['driver_sha256'],
               core_sha256=native['binary_sha256'], pyttn_sha256=records['pyttn']['pyttn_binary_sha256'])
(args.directory/'comparison-threeway.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
if not summary['numerical_passed']:
    raise SystemExit(1)

