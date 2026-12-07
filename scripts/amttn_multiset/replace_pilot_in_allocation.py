"""Replace only this task's pilot while retaining its assigned GPUs.

The original V100 job and the pending 100-step resident controls are not touched.
Completed pilot data stay in their original directory. The matched run uses a
new immutable driver snapshot and output suffix within the same allocation.
"""
import argparse,json,os,signal,subprocess,time,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--script',type=Path,required=True)
p.add_argument('--root',type=Path,required=True);p.add_argument('--paper-repo',type=Path);p.add_argument('--paper-engine',type=Path)
args=p.parse_args()
if os.environ.get('SLURM_JOB_ID')!=args.job:raise RuntimeError('Run this controller inside its explicit allocation')
def processes():
    result={}
    for f in Path('/proc').iterdir():
        if not f.name.isdigit():continue
        try:
            if f.stat().st_uid!=os.getuid():continue
            command=f.joinpath('cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
            if not command.strip():continue
            status=f.joinpath('status').read_text();ppid=int(next(s.split()[1] for s in status.splitlines() if s.startswith('PPid:')))
            result[int(f.name)]=(ppid,command)
        except (OSError,StopIteration):pass
    return result
data=processes();shell=[pid for pid,(parent,command) in data.items() if '/var/spool/slurmd/job'+args.job+'/slurm_script' in command]
if len(shell)!=1:raise RuntimeError('Cannot uniquely identify the owned original batch shell')
shell=shell[0]
launchers=[pid for pid,(parent,command) in data.items() if parent==shell and 'mpirun' in command and 'run_mpi_host.py' in command]
if len(launchers)!=1:raise RuntimeError('Refusing to stop anything except the active owned pilot launcher')
descendants=set(launchers)
while True:
    more={pid for pid,(parent,_) in data.items() if parent in descendants}
    if more<=descendants:break
    descendants.update(more)
record=dict(job=args.job,original_shell=shell,pilot_processes=sorted(descendants),reason='match resident SVD parallelism at four lanes',
            original_pilot_preserved=str(args.root/'results'/args.job))
os.kill(shell,signal.SIGSTOP)
for pid in launchers:os.kill(pid,signal.SIGTERM)
for _ in range(60):
    alive=set(processes()).intersection(descendants)
    if not alive:break
    time.sleep(.5)
else:
    for pid in alive:
        try:os.kill(pid,signal.SIGKILL)
        except ProcessLookupError:pass
    time.sleep(2)
log=args.root/'matched-controller.log'
status=1
try:
    if args.paper_repo and args.paper_engine:
        checks=[]
        for ranks in [1,2,4]:
            with (args.root/('paper-mps-gpu-%d.log'%ranks)).open('w') as stream:
                checks.append(subprocess.run(['mpirun','--oversubscribe','--bind-to','none','-np',str(ranks),
                    sys.executable,str(args.paper_repo/'scripts/amttn_multiset/check_mpi_mps.py'),
                    '--repo',str(args.paper_repo),'--engine',str(args.paper_engine),'--device','0'],stdout=stream,stderr=subprocess.STDOUT).returncode)
        record['paper_mps_gpu_checks']=checks
    with log.open('w') as stream:
        status=subprocess.run(['bash',str(args.script)],stdout=stream,stderr=subprocess.STDOUT).returncode
    record['matched_status']=status
finally:
    (args.root/'pilot-replacement.json').write_text(json.dumps(record,indent=2))
    subprocess.run(['scancel',args.job],check=False)
raise SystemExit(status)
