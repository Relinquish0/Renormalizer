"""Export accepted timing/accuracy pairs and artifact checksums."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('root', type=Path)
args = parser.parse_args()
root = args.root
timing = json.loads((root/'timing-comparison.json').read_text())
accuracy = json.loads((root/'comparison.json').read_text())
accepted_accuracy = {(r['device'], r['chi']): r for r in accuracy}
expected = {('cpu', 64), ('gpu', 64), ('gpu', 256), ('gpu', 512)}
assert {(r['device'], r['chi']) for r in timing} == expected
assert set(accepted_accuracy) == expected
rows = []
for item in timing:
    key = (item['device'], item['chi'])
    check = accepted_accuracy[key]
    assert item['initial_sha256'] == check['initial_sha256']
    assert item['solves'] == check['solves'] == 3960
    for kind in ['native', 'pyttn']:
        assert item['comparisons'][kind]['population_passed']
        assert check['comparisons'][kind]['population_passed']
    distances = {}
    cleanup = {}
    for phase, record in [('timing', item), ('accuracy', check)]:
        path = root/'results'/record['job']/'state-comparison.json'
        state = json.loads(path.read_text())
        assert state['passed']
        distances[phase] = state['state_distance']
    for mode in ['python', 'native', 'pyttn']:
        raw = json.loads((root/'results'/item['job']/('%s-%s-chi%d.json' % (mode, item['device'], item['chi']))).read_text())
        assert raw['collect_after_step'] and len(raw['collection_records']) == 20
        cleanup[mode] = sum(r['seconds'] for r in raw['collection_records'])
    rows.append(dict(device=item['device'], chi=item['chi'],
                     timing_job=item['job'], accuracy_job=check['job'],
                     python_seconds=item['timings']['python'],
                     cpp_local_seconds=item['timings']['native'],
                     pyttn_seconds=item['timings']['pyttn'],
                     speedup_vs_python=item['comparisons']['native']['speedup_vs_python'],
                     population_max_abs=check['comparisons']['native']['population_max_abs'],
                     timing_state_distance=distances['timing'],
                     accuracy_state_distance=distances['accuracy']))
    rows[-1].update(python_cleanup_seconds=cleanup['python'], cpp_local_cleanup_seconds=cleanup['native'],
                    pyttn_cleanup_seconds=cleanup['pyttn'],
                    cpp_plan_cache_hits=item['native_stats']['plan_cache']['hits'],
                    cpp_plan_cache_misses=item['native_stats']['plan_cache']['misses'])
rows.sort(key=lambda r: (r['device'], r['chi']))
with (root/'summary.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(root/'accepted-summary.json').write_text(json.dumps(rows, indent=2))
paths = [p for p in (root/'results').rglob('*') if p.is_file() and p.suffix in ('.json', '.trace')]
paths += [root/name for name in ['comparison.json', 'timing-comparison.json', 'accepted-summary.json',
                                 'summary.csv', 'math-source-check.json', 'run.py', 'adapter.py',
                                 'bench.sh', 'clean_bench.sh', 'clean_timing.sh']]
manifest = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
(root/'manifest.json').write_text(json.dumps(manifest, indent=2))
print(json.dumps(rows, indent=2))
