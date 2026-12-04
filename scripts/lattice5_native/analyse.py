"""Summarize completed pairs without relaxing trajectory acceptance thresholds."""
import argparse
import json
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('results', type=Path)
parser.add_argument('--timing', action='store_true')
args = parser.parse_args()
summaries = []
for folder in sorted(args.results.iterdir()):
    if not folder.is_dir():
        continue
    records = {}
    for file in folder.glob('*.json'):
        record = json.loads(file.read_text())
        schedule = record.get('observation_schedule', 'every-step')
        selected = (schedule == 'final-only') if args.timing else (schedule == 'every-step')
        selected = selected and record.get('collect_after_step') is True
        if record.get('status') == 'completed' and record.get('steps') == 20 and selected:
            records[record['mode']] = record
    if not {'python', 'native', 'pyttn'} <= records.keys():
        continue
    reference = records['python']
    assert records['native']['native_stats']['applications'] == records['native']['matvecs']
    assert records['native']['native_stats']['graphs'] == records['native']['solves']
    comparisons = {}
    for mode in ('native', 'pyttn'):
        value = records[mode]
        for key in ('chi', 'device', 'dt', 'initial_sha256', 'source_scripts_sha256', 'harness_source_sha256', 'collect_after_step', 'sweep_sha256', 'solves', 'node', 'cpu', 'gpu'):
            assert value[key] == reference[key], key
        a, b = np.array(reference['population']), np.array(value['population'])
        assert a.shape == b.shape == ((1, 25) if args.timing else (21, 25))
        delta = a-b
        comparisons[mode] = dict(population_max_abs=float(np.max(np.abs(delta))),
                                 population_rmsd=float(np.sqrt(np.mean(delta**2))),
                                 population_passed=bool(np.allclose(a, b, rtol=1e-6, atol=1e-8)),
                                 max_norm_error=float(np.max(np.abs(b.sum(axis=1)-1))),
                                 speedup_vs_python=reference['total_evolution_seconds']/value['total_evolution_seconds'])
    row = dict(job=folder.name, chi=reference['chi'], device=reference['device'],
               timings={mode: r['total_evolution_seconds'] for mode, r in records.items()},
               comparisons=comparisons,
               native_stats=records['native']['native_stats'],
               solves=reference['solves'], initial_sha256=reference['initial_sha256'])
    summaries.append(row)
target = args.results.parent/('timing-comparison.json' if args.timing else 'comparison.json')
target.write_text(json.dumps(summaries, indent=2))
print(json.dumps(summaries, indent=2))
if any(not c['population_passed'] for row in summaries for c in row['comparisons'].values()):
    raise SystemExit(1)
