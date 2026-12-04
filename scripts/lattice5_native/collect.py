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
    for phase, record in [('timing', item), ('accuracy', check)]:
        path = root/'results'/record['job']/'state-comparison.json'
        state = json.loads(path.read_text())
        assert state['passed']
        distances[phase] = state['state_distance']
    rows.append(dict(device=item['device'], chi=item['chi'],
                     timing_job=item['job'], accuracy_job=check['job'],
                     python_seconds=item['timings']['python'],
                     cpp_local_seconds=item['timings']['native'],
                     pyttn_seconds=item['timings']['pyttn'],
                     speedup_vs_python=item['comparisons']['native']['speedup_vs_python'],
                     population_max_abs=check['comparisons']['native']['population_max_abs'],
                     timing_state_distance=distances['timing'],
                     accuracy_state_distance=distances['accuracy']))
rows.sort(key=lambda r: (r['device'], r['chi']))
with (root/'summary.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
paths = [p for p in (root/'results').rglob('*') if p.is_file() and p.suffix in ('.json', '.trace')]
manifest = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
(root/'manifest.json').write_text(json.dumps(manifest, indent=2))
(root/'accepted-summary.json').write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
