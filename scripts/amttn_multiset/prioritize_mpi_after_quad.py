"""Release only a completed four-GPU phase; never interrupt numerical controls.

This optional scheduling helper acts only on the explicitly named owned job.
If its one-GPU numerical phase already started, it leaves that job running.
"""
import argparse,json,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--root',type=Path,required=True)
p.add_argument('--record',type=Path,required=True);args=p.parse_args()
base=args.root/'results'/args.job
while True:
    active=subprocess.check_output(['squeue','-h','-j',args.job,'-o','%T'],text=True).strip()
    if not active:
        result=dict(action='left_finished_job_unchanged',job=args.job);break
    if active!='RUNNING':time.sleep(2);continue
    complete=True
    for chi in [80,128]:
        try:
            v=json.loads((base/('chi%d'%chi)/'4gpu-device.json').read_text())
            complete=complete and v['status']=='completed' and len(v['evolution_seconds'])==100 and v['gpus']==4
        except (OSError,ValueError):complete=False
    if not complete:time.sleep(2);continue
    safe=True
    for chi in [80,128]:
        file=base/('chi%d'%chi)/'1gpu.json'
        if file.exists():
            try:v=json.loads(file.read_text());safe=safe and v['status']=='setup' and not v['evolution_seconds']
            except (OSError,ValueError):safe=False
    if not safe:
        result=dict(action='left_single_gpu_phase_running',job=args.job);break
    info=subprocess.check_output(['scontrol','show','job',args.job,'--oneliner'],text=True)
    if 'UserId=zengjj(' not in info or 'JobName=amttn-four-a100-host ' not in info:
        raise RuntimeError('Owned baseline job identity changed; no scheduling action taken')
    subprocess.run(['scancel',args.job],check=True)
    result=dict(action='released_after_both_four_gpu_runs_completed_before_single_gpu_evolution',job=args.job)
    break
args.record.parent.mkdir(parents=True,exist_ok=True);args.record.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
