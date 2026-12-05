"""Collect three-way same-allocation timings only after all numerical gates pass."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('root', type=Path)
args = parser.parse_args()
root = args.root
jobs = {64: ('523503', '523504'), 256: ('523505', '523506'), 512: ('523507', '523508')}
rows = []
for chi, (timing_job, accuracy_job) in jobs.items():
    groups = {}
    for phase, job in [('timing', timing_job), ('accuracy', accuracy_job)]:
        folder = root/'results'/job
        result = json.loads((folder/'comparison-threeway.json').read_text())
        assert result['numerical_passed'] and result['steps'] == result['native_steps'] == 20
        assert result['chi'] == chi and result['observe_every_step'] == (phase == 'accuracy')
        distances = {}
        for mode in ['native', 'pyttn']:
            state = json.loads((folder/('state-comparison-'+mode+'.json')).read_text())
            assert state['passed']
            distances[mode] = state['state_distance']
        groups[phase] = result, distances
    t, td = groups['timing']
    a, ad = groups['accuracy']
    row = dict(chi=chi, timing_job=timing_job, accuracy_job=accuracy_job)
    for mode in ['python', 'native', 'pyttn']:
        row[mode+'_evolution_seconds'] = t['evolution_seconds'][mode]
        row[mode+'_workload_seconds'] = a['workload_seconds'][mode]
    for mode in ['native', 'pyttn']:
        row[mode+'_population_max_abs'] = a['comparisons'][mode]['population_max_abs']
        row[mode+'_state_distance_max'] = max(td[mode], ad[mode])
        row[mode+'_evolution_speedup_vs_python'] = row['python_evolution_seconds']/row[mode+'_evolution_seconds']
        row[mode+'_workload_speedup_vs_python'] = row['python_workload_seconds']/row[mode+'_workload_seconds']
    rows.append(row)
(root/'summary-threeway.json').write_text(json.dumps(rows, indent=2))
with (root/'summary-threeway.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
paths = [p for p in (root/'results').rglob('*') if p.is_file() and p.suffix in ('.json', '.trace')]
paths += [root/name for name in ['summary-threeway.json', 'summary-threeway.csv', 'run_ttns.py',
                                 'bench_ttns_threeway.sh', 'compare_ttns_threeway.py', 'state_ttns_threeway.py']]
manifest = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
(root/'manifest-threeway.json').write_text(json.dumps(manifest, indent=2))
print(json.dumps(rows, indent=2))
