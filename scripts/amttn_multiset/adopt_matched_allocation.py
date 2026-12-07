"""Retain the owned allocation while replacing the measured slow-pack pilot.

Only the previous controller and its matched subprocess are stopped. The
protected V100 run and the queued 100-step resident controls are untouched.
"""
import argparse,json,os,signal,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--script',type=Path,required=True)
p.add_argument('--root',type=Path,required=True);args=p.parse_args()
if os.environ.get('SLURM_JOB_ID')!=args.job:raise RuntimeError('Wrong owned allocation')
def processes():
    result={}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:
            if path.stat().st_uid!=os.getuid():continue
            argv=[x.decode(errors='replace') for x in path.joinpath('cmdline').read_bytes().split(b'\0') if x]
            if not argv:continue
            status=path.joinpath('status').read_text();parent=int(next(s.split()[1] for s in status.splitlines() if s.startswith('PPid:')))
            result[int(path.name)]=(parent,argv)
        except (OSError,StopIteration):pass
    return result
data=processes();candidates=[]
for pid,(parent,argv) in data.items():
    if any(a.endswith('replace_pilot_in_allocation.py') for a in argv) and '--job' in argv and argv[argv.index('--job')+1]==args.job:
        candidates.append(pid)
if len(candidates)!=1:raise RuntimeError('Cannot uniquely identify the previous owned controller')
controller=candidates[0]
shell=[pid for pid,(parent,argv) in data.items() if parent==controller and any(a.endswith('curie_mpi_gpu.sh') for a in argv)]
if len(shell)!=1:raise RuntimeError('Cannot uniquely identify its matched subprocess')
shell=shell[0];descendants={shell}
while True:
    more={pid for pid,(parent,argv) in data.items() if parent in descendants}
    if more<=descendants:break
    descendants.update(more)
os.kill(controller,signal.SIGSTOP);os.kill(shell,signal.SIGSTOP)
for pid in descendants-{shell}:
    try:os.kill(pid,signal.SIGTERM)
    except ProcessLookupError:pass
for _ in range(60):
    alive=(set(processes())&descendants)-{shell}
    if not alive:break
    time.sleep(.5)
else:
    for pid in alive:
        try:os.kill(pid,signal.SIGKILL)
        except ProcessLookupError:pass
    time.sleep(2)
record=dict(job=args.job,previous_controller=controller,previous_subprocess=shell,
            reason='bit-preserving host layout/packing optimization after measured bottleneck',
            previous_results=str(args.root/'results'/(args.job+'-svd4')))
status=1
try:
    with (args.root/'layout-controller.log').open('w') as stream:
        status=subprocess.run(['bash',str(args.script)],stdout=stream,stderr=subprocess.STDOUT).returncode
    record['status']=status
finally:
    (args.root/'layout-replacement.json').write_text(json.dumps(record,indent=2))
    subprocess.run(['scancel',args.job],check=False)
raise SystemExit(status)
