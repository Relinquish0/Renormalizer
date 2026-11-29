#!/usr/bin/env python3
"""Install: bash code_multiGPUms/environment/install.sh [--cpu]
Activate: source code_multiGPUms/environment/activate.sh
Inspect: python code_multiGPUms/reproduce.py plan [CASE|all]
Validate: python code_multiGPUms/reproduce.py smoke [CASE|all] --output /tmp/paper-smoke
Submit: python code_multiGPUms/reproduce.py submit CASE --sbatch-arg=--partition=YOUR_PARTITION

Paper plans retain the original physical models, bond dimensions and sampling.
Smoke checks use explicitly smaller calculations and never replace paper data.
No job is submitted by plan, check, or smoke. Surface-hopping arrays schedule
their reducer with an afterok dependency. TTNS continuation jobs retain options.
"""
import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
ENV = ROOT / 'environment'
CASES = ('Memory_Scaling', '21x21_multiGPU_scaling', '11x11_accuracy_efficiency',
         '29x29_1mode', '15x15_2mode', '15x15_1mode', 'p3ht_ttns', 'pbi_spectra')


@dataclass
class Task:
    case: str
    label: str
    script: str
    ranks: int = 1
    memory: str = '64G'
    parameters: dict = field(default_factory=dict)
    cpu: bool = False
    reducer: str = ''


def plans(case):
    tasks = []
    def add(label, script, ranks=1, memory='64G', cpu=False, reducer='', **parameters):
        tasks.append(Task(case, label, script, ranks, memory, parameters, cpu, reducer))
    if case == 'Memory_Scaling':
        for lattice, memory in [(5,'8G'),(9,'32G'),(13,'96G'),(17,'192G'),(21,'384G'),(25,'768G'),(29,'1200G')]:
            add(str(lattice)+'x'+str(lattice), 'submit.slurm', memory=memory, LATTICE=str(lattice))
    elif case == '21x21_multiGPU_scaling':
        for ranks in [1,2,4,6,8]:
            add(str(ranks)+'gpu', '1gpu_growth24/submit.slurm' if ranks == 1 else 'submit_multi.slurm',
                ranks=ranks, memory='512G', EXPECTED_GPU_COUNT=str(ranks))
    elif case == '11x11_accuracy_efficiency':
        for chi in [8,16,24,32,48,64,128,160,192,224,256,384,408]:
            add('singleset_chi'+str(chi), 'serial/submit_singleset.slurm', MAX_BONDDIM=str(chi))
        for chi in [4,6,8,16,32,48,64]:
            add('multiset_chi'+str(chi), 'serial/submit_multiset.slurm', MAX_BONDDIM=str(chi))
        for chi in [4,8,16,32,48,64,128]:
            add('multiset_4gpu_chi'+str(chi), 'multiset_4gpu/submit.slurm', ranks=4,
                memory='128G', MAX_BONDDIM=str(chi))
    elif case == '29x29_1mode':
        add('singleset_chi64', 'singleset/submit.slurm', memory='128G')
        for chi in [32,64]:
            add('multiset_chi'+str(chi), 'multiset/submit.slurm', ranks=4, memory='512G', MAX_BONDDIM=str(chi),
                SAVE_FINAL_MPS='1', CKPT_INTERVAL_TIME='0.2')
        add('surface_hopping', 'surface_hopping/submit.slurm', memory='8G', cpu=True,
            reducer='surface_hopping/merge.slurm')
    elif case.startswith('15x15_'):
        for method in ['singleset','multiset']:
            for chi in [24,48]:
                add(method+'_chi'+str(chi), method+'_chi'+str(chi)+'/submit.slurm',
                    ranks=4 if method=='multiset' else 1,
                    memory='512G' if case=='15x15_2mode' and method=='multiset' else '256G')
        add('surface_hopping', 'surface_hopping/submit.slurm', memory='2G', cpu=True,
            reducer='surface_hopping/finalize.slurm')
    elif case == 'p3ht_ttns':
        for family, single_script in [('treex','submit.slurm'),('tree','submit_tree.slurm'),('chain','submit_chain.slurm')]:
            for chi in [64,128,256] + ([512] if family=='chain' else []):
                add(f'{family}_singleset_chi{chi}', 'singleset_reference/'+single_script,
                    memory='256G', MAX_BONDDIM=str(chi))
            for chi in [16,32,64,128]:
                directory='multiset_mps' if family=='chain' else 'multiset_ttns'
                script='submit_tree.slurm' if family=='tree' else 'submit.slurm'
                ranks=8 if family=='tree' and chi==128 else 4
                add(f'{family}_multiset_chi{chi}', directory+'/'+script, ranks=ranks, memory='256G',
                    MAX_BONDDIM=str(chi), DT_FS='0.5' if family=='treex' and chi==128 else '1')
                if chi==16 and family in ('tree','treex'):
                    tasks[-1].parameters['STARTUP_SUBSTEPS_N']='10'
                    if family=='treex':
                        tasks[-1].parameters.update(EARLY_DT_FS='0.5',EARLY_UNTIL_FS='20')
        for ranks in [1,2,4,8]:
            add('resources_'+str(ranks)+'gpu', 'resources/submit.slurm', ranks=ranks, memory='256G')
    elif case == 'pbi_spectra':
        for chi in [8,16,32,48,64,128]:
            for spectrum in ['abs','emi']:
                add(f'{spectrum}_singleset_chi{chi}', f'submit_{spectrum}_singleset.slurm', MAX_BONDDIM=str(chi))
                runner='emi_multiset_ancilla' if spectrum=='emi' and chi<=48 else spectrum+'_multiset'
                add(f'{spectrum}_multiset_chi{chi}', 'submit_'+runner+'.slurm', MAX_BONDDIM=str(chi))
    return tasks


def runtime_python():
    prefix = Path(os.environ.get('REPRO_PREFIX') or
        ((ENV/'prefix').read_text().strip() if (ENV/'prefix').exists() else ENV/'.runtime'))
    path = prefix/'bin/python'
    return str(path) if path.exists() else sys.executable


def runtime_env():
    # Source the same activation used by every Slurm script, including SPADE's
    # dynamic libraries. Only the resulting subprocess environment is affected.
    command = ['bash','-c','source "$1"; env -0','bash',str(ENV/'activate.sh')]
    raw = subprocess.check_output(command)
    return dict(part.decode().split('=',1) for part in raw.split(b'\0') if b'=' in part)


def submit(task, options, cpu_options=(), gpu_options=(), after=None):
    output = ROOT/task.case/'result'/task.label
    output.mkdir(parents=True, exist_ok=True)
    progress=output/'progress.json'
    if not after and progress.exists() and json.loads(progress.read_text()).get('status')=='complete':
        print(task.case,task.label,'already complete; skipped',flush=True)
        return None
    if not after and task.reducer and (output/('combined/spade_populations.npz' if task.case=='29x29_1mode' else 'fc/combined/spade_populations.npz')).exists():
        print(task.case,task.label,'ensemble already complete; skipped',flush=True)
        return None
    script = ROOT/task.case/'code'/task.script
    resources = ['--ntasks='+str(task.ranks), '--mem='+task.memory,
                 '--job-name='+task.case+'_'+task.label,
                 '--time=' + ('1-00:00:00' if task.cpu else '7-00:00:00'),
                 '--output='+str(output/'slurm_%A_%a.log')]
    if not task.cpu:
        resources += ['--gpus-per-node='+str(task.ranks)]
    resources += list(options) + list(cpu_options if task.cpu else gpu_options)
    environment = runtime_env()
    # A paper plan must not inherit a previous shell's small smoke model.
    for name in ['NROW','NCOL','LATTICE','OMEGA_0','J','G','NU_MAX','MAX_BONDDIM',
                 'PERIODIC','INITIAL_SITE','EVOLVE_DT','NSTEPS','N_STEPS','N_SNAPSHOTS',
                 'MODE_FREQUENCIES','MODE_COUPLINGS','DT_FS','TOTAL_FS','EARLY_DT_FS',
                 'EARLY_UNTIL_FS','STARTUP_SUBSTEPS_N','INSTEPS','TEMPERATURE_K',
                 'RESUME_FROM','RESUME','SCAN_CPU_SMOKE','REPRO_SEGMENT_STEPS',
                 'REPRO_JOB_END_EPOCH','WT_JOB_END_EPOCH','SLURM_JOB_END_TIME']:
        environment.pop(name,None)
    if not task.cpu:environment['RENO_NO_GPU']='0'
    environment.update({str(k):str(v) for k,v in task.parameters.items()})
    environment.update(OUTPUT_DIR=str(output), SPADE_RUN_ROOT=str(output),
        REPRO_AUTO_CONTINUE='1', REPRO_SBATCH_ARGS=json.dumps(resources))
    request=output/'continuation_request.json'
    if not after and request.exists():
        recovery=json.loads(request.read_text())
        environment['RESUME_FROM']=recovery['checkpoint']
        if recovery.get('resume_kind')=='singleset_mps':environment['RESUME']='1'
    if after:
        resources += ['--dependency=afterok:'+after]
    result = subprocess.check_output(['sbatch','--parsable',*resources,'--export=ALL',str(script)],
                                    env=environment, text=True).strip().split(';')[0]
    print(task.case, task.label, 'submitted:', result, flush=True)
    if task.reducer:
        reducer = Task(task.case, task.label, task.reducer, memory='16G', cpu=True)
        submit(reducer, options, cpu_options, gpu_options, after=result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ['plan','submit','smoke']:
        p = sub.add_parser(name)
        p.add_argument('case', choices=['all',*CASES], nargs='?', default='all')
        if name=='submit':
            p.add_argument('--sbatch-arg', action='append', default=[], help='For example --sbatch-arg=--partition=gpu')
            p.add_argument('--cpu-sbatch-arg', action='append', default=[], help='Additional options for Surface-hopping arrays and reducers')
            p.add_argument('--gpu-sbatch-arg', action='append', default=[], help='Additional options for quantum GPU jobs')
        if name=='smoke':
            p.add_argument('--output', type=Path, default=None)
    p = sub.add_parser('check');p.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.command=='check':
        return subprocess.call([runtime_python(),str(ENV/'doctor.py')]+(['--gpu'] if args.gpu else []),env=runtime_env())
    cases = CASES if args.case=='all' else [args.case]
    if args.command=='smoke':
        output = (args.output or Path(tempfile.mkdtemp(prefix='mspaper-smoke-'))).resolve()
        output.mkdir(parents=True,exist_ok=True)
        return subprocess.call([runtime_python(),str(ENV/'smoke.py'),'--output',str(output),*cases],env=runtime_env())
    for case in cases:
        for task in plans(case):
            script=ROOT/task.case/'code'/task.script
            if not script.is_file():raise FileNotFoundError(script)
            if args.command=='plan':
                print(task.case, task.label, f'{task.ranks} ranks', task.memory,
                      task.script, ' '.join(str(k)+'='+str(v) for k,v in task.parameters.items()))
            else:
                submit(task,args.sbatch_arg,args.cpu_sbatch_arg,args.gpu_sbatch_arg)
    return 0


if __name__=='__main__':
    sys.exit(main())
