"""Export only complete, numerically accepted full-sweep TTNS pairs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('root', type=Path)
args = parser.parse_args()
root = args.root
jobs = {64: ('523461', '523462'), 256: ('523463', '523464'), 512: ('523465', '523466')}
rows, binary_hashes, compiler_hashes = [], set(), set()
for chi, (timing_job, accuracy_job) in jobs.items():
    pairs = {}
    for label, job in [('timing', timing_job), ('accuracy', accuracy_job)]:
        folder = root/'results'/job
        comparison = json.loads((folder/'comparison.json').read_text())
        state = json.loads((folder/'state-comparison.json').read_text())
        assert comparison['numerical_passed'] and state['passed']
        assert comparison['steps'] == comparison['native_steps'] == 20
        assert comparison['python_numeric_guard'] and comparison['solves_per_trajectory'] == 3960
        assert comparison['chi'] == chi
        assert comparison['observe_every_step'] == (label == 'accuracy')
        raw = {mode: json.loads((folder/('%s-gpu-chi%d.json' % (mode, chi))).read_text())
               for mode in ['python', 'native']}
        assert raw['native']['svd_count_per_step'] == 196
        assert len(raw['native']['cleanup_seconds']) == len(raw['python']['cleanup_seconds']) == 20
        assert raw['native']['context_stats']['cache_limit_bytes'] == 8*1024**3
        binary_hashes.add(comparison['binary_sha256'])
        compiler_hashes.add(raw['native']['compiler_sha256'])
        pairs[label] = comparison, state, raw
    t, ts, tr = pairs['timing']
    a, acs, ar = pairs['accuracy']
    assert tr['native']['initial_sha256'] == ar['native']['initial_sha256']
    rows.append(dict(
        chi=chi, timing_job=timing_job, accuracy_job=accuracy_job,
        python_evolution_seconds=t['evolution_seconds']['python'],
        cpp_evolution_seconds=t['evolution_seconds']['native'], evolution_speedup=t['evolution_speedup'],
        python_workload_seconds=a['workload_seconds']['python'],
        cpp_workload_seconds=a['workload_seconds']['native'], workload_speedup=a['workload_speedup'],
        population_max_abs=a['population_max_abs'], population_rmsd=a['population_rmsd'],
        timing_state_distance=ts['state_distance'], accuracy_state_distance=acs['state_distance'],
        native_import_seconds=tr['native']['native_import_seconds'],
        snapshot_seconds=sum(ar['native']['snapshot_seconds']),
        reference_svd_tensor_bytes_per_step=tr['native']['reference_svd_tensor_bytes_per_step'],
        native_explicit_h2d_bytes_per_step=max(t['native_explicit_h2d_per_step']),
        native_explicit_d2h_bytes_per_step=max(t['native_explicit_d2h_per_step']),
        cpp_system_allocations_after_first=sum(r['system_allocations'] for r in tr['native']['explicit_native_transfers'][1:]),
        cpp_system_frees_after_first=sum(r['system_frees'] for r in tr['native']['explicit_native_transfers'][1:]),
        cpp_peak_live_bytes=tr['native']['context_stats']['peak_live_bytes'],
        cpp_cached_bytes_at_end=tr['native']['context_stats']['cached_bytes'],
    ))
assert len(binary_hashes) == len(compiler_hashes) == 1
(root/'summary.json').write_text(json.dumps(rows, indent=2))
with (root/'summary.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
paths = [p for p in (root/'results').rglob('*') if p.is_file() and p.suffix in ('.json', '.trace')]
paths += [root/'summary.json', root/'summary.csv', root/'run_ttns.py', root/'bench_ttns.sh',
          root/'repo/renormalizer/_core/ttns.py', root/'repo/cpp/engine/ttns.cu',
          root/'repo/cpp/engine/ttns.hpp', root/'repo/cpp/engine/core.hpp',
          root/'repo/cpp/engine/tensor.cu', root/'repo/cpp/engine/bindings.cpp']
manifest = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
(root/'manifest.json').write_text(json.dumps(manifest, indent=2))
(root/'provenance.json').write_text(json.dumps(dict(binary_sha256=next(iter(binary_hashes)),
                                                   compiler_sha256=next(iter(compiler_hashes))), indent=2))
print(json.dumps(rows, indent=2))
