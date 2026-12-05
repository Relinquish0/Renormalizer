"""Strict numerical/timing summary of a complete native TTNS pair."""
import argparse
import json
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('directory', type=Path)
args = parser.parse_args()
files = {mode: next(args.directory.glob(mode+'-gpu-chi*.json')) for mode in ['python', 'native']}
records = {mode: json.loads(file.read_text()) for mode, file in files.items()}
a, b = records['python'], records['native']
for key in ['chi', 'steps', 'dt', 'node', 'gpu', 'gpu_bus', 'cpu', 'cpu_affinity',
            'initial_sha256', 'model_sha256', 'matched_policy_sha256', 'observe_every_step',
            'sweep_sha256', 'solves']:
    assert a[key] == b[key], key
assert a['status'] == b['status'] == 'completed'
assert b['python_numeric_guard'] and b['executed_native_steps'] == b['steps']
assert b['solves'] == 198*b['steps']
x, y = np.asarray(a['population']), np.asarray(b['population'])
assert x.shape == y.shape == ((a['steps']+1 if a['observe_every_step'] else 2), 25)
error = np.max(np.abs(x-y))
passed = bool(np.isfinite(x).all() and np.isfinite(y).all()
              and np.allclose(x, y, rtol=1e-6, atol=1e-8)
              and max(np.max(np.abs(x.sum(axis=1)-1)), np.max(np.abs(y.sum(axis=1)-1))) < 1e-10)
result = dict(chi=a['chi'], steps=a['steps'], observe_every_step=a['observe_every_step'],
              complete=True, numerical_passed=passed, population_max_abs=float(error),
              population_rmsd=float(np.sqrt(np.mean((x-y)**2))),
              population_rtol=1e-6, population_atol=1e-8,
              gpu=a['gpu'], gpu_bus=a['gpu_bus'], cpu_affinity=a['cpu_affinity'],
              evolution_seconds={mode: r['total_evolution_seconds'] for mode, r in records.items()},
              workload_seconds={mode: r['workload_seconds'] for mode, r in records.items()},
              evolution_speedup=a['total_evolution_seconds']/b['total_evolution_seconds'],
              workload_speedup=a['workload_seconds']/b['workload_seconds'],
              native_steps=b['executed_native_steps'], python_numeric_guard=b['python_numeric_guard'],
              solves_per_trajectory=b['solves'],
              native_explicit_h2d_per_step=[d['h2d_bytes'] for d in b['explicit_native_transfers']],
              native_explicit_d2h_per_step=[d['d2h_bytes'] for d in b['explicit_native_transfers']],
              binary_sha256=b['binary_sha256'])
if 'driver_sha256' in a:
    assert a['driver_sha256'] == b['driver_sha256']
    result['driver_sha256'] = b['driver_sha256']
(args.directory/'comparison.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
if not passed:
    raise SystemExit(1)
