"""Run one small, real numerical path per case, plus all spectral branches and native solvers."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('cases',nargs='+')
    args=parser.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).resolve().parents[1]
    workspace=output/'workspace/code_multiGPUms'
    if workspace.exists():raise FileExistsError('Use a new smoke output directory: '+str(output))
    shutil.copytree(source,workspace,ignore=shutil.ignore_patterns('vendor','.runtime','.cache','result','__pycache__'))
    for case in args.cases:(workspace/case/'result').mkdir(exist_ok=True)
    records=[]
    for case in args.cases:
        modes=['default']
        if case=='11x11_accuracy_efficiency':modes=['singleset','multiset']
        if case=='pbi_spectra':modes=['run_abs_singleset','run_abs_multiset','run_emi_singleset','run_emi_multiset','run_emi_multiset_ancilla']
        if case in ['29x29_1mode','15x15_1mode','15x15_2mode']:modes+=['native-spade']
        for mode in modes:
            target=output/case/mode;target.mkdir(parents=True,exist_ok=True)
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
            command=[sys.executable,str(workspace/'environment/smoke_worker.py'),case,mode,
                     '--root',str(workspace),'--output',str(target)]
            try:
                with (target/'run.log').open('w') as log:
                    result=subprocess.run(command,cwd=target,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=300)
                status='passed' if result.returncode==0 else 'failed'
            except subprocess.TimeoutExpired:status='timeout'
            records.append(dict(case=case,mode=mode,status=status,log=str(target/'run.log')))
            print(status.upper(),case,mode,flush=True)
            with (output/'validation.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=['case','mode','status','log']);writer.writeheader();writer.writerows(records)
    return int(any(row['status']!='passed' for row in records))


if __name__=='__main__':sys.exit(main())
