"""Accept complete three-way runs and export resident observation evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('root',type=Path)
root=p.parse_args().root
rows=[]
for chi, job in [(64,523564),(256,523565),(512,523566)]:
    folder=root/'results'/str(job)
    check=json.loads((folder/'comparison-threeway.json').read_text())
    assert check['numerical_passed'] and check['steps']==check['native_steps']==20
    assert check['observe_every_step'] and check['python_numeric_guard']
    raw={mode:json.loads((folder/('%s-gpu-chi%d.json'%(mode,chi))).read_text()) for mode in ['python','native','pyttn']}
    native=raw['native']
    assert native['resident_populations'] and len(native['observation_transfers'])==21
    assert all(v=={'h2d_bytes':0,'d2h_bytes':10000} for v in native['observation_transfers'])
    # The only snapshot is final correctness export after the timed workload.
    assert len(native['snapshot_seconds'])==1
    row=dict(chi=chi,job=job)
    for mode in raw:
        row[mode+'_workload_seconds']=raw[mode]['workload_seconds']
        row[mode+'_evolution_seconds']=raw[mode]['total_evolution_seconds']
        row[mode+'_observation_seconds']=sum(raw[mode]['observation_seconds'])
    for mode in ['native','pyttn']:
        state=json.loads((folder/('state-comparison-'+mode+'.json')).read_text())
        assert state['passed']
        row[mode+'_population_max_abs']=check['comparisons'][mode]['population_max_abs']
        row[mode+'_state_distance']=state['state_distance']
    row['native_speedup_vs_python']=row['python_workload_seconds']/row['native_workload_seconds']
    row['native_speedup_vs_pyttn']=row['pyttn_workload_seconds']/row['native_workload_seconds']
    rows.append(row)
(root/'summary.json').write_text(json.dumps(rows,indent=2))
with (root/'summary.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
paths=[v for v in (root/'results').rglob('*') if v.is_file() and v.suffix in ('.json','.trace')]
paths += [root/'summary.json',root/'summary.csv',root/'run_ttns.py',root/'bench.sh',root/'compare.py']
(root/'manifest.json').write_text(json.dumps({str(v.relative_to(root)):hashlib.sha256(v.read_bytes()).hexdigest() for v in paths},indent=2))
print(json.dumps(rows,indent=2))
