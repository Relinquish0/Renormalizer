"""Run a workload and submit a continuation only after a verified checkpoint."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


def allocation():
    if not os.getenv('SLURM_JOB_ID'):
        return {}
    result = subprocess.run(['scontrol', 'show', 'job', '--oneliner', os.environ['SLURM_JOB_ID']],
                            capture_output=True, text=True)
    return dict(token.split('=', 1) for token in result.stdout.split() if '=' in token)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--script', type=Path, required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    info = allocation()
    if not os.getenv('REPRO_JOB_END_EPOCH') and info.get('EndTime') not in (None, 'Unknown', 'Unlimited'):
        os.environ['REPRO_JOB_END_EPOCH'] = str(datetime.fromisoformat(info['EndTime']).timestamp())
    code = subprocess.call(command)
    if code:
        return code
    output = Path(os.environ['OUTPUT_DIR'])
    request = output / 'continuation_request.json'
    progress = output / 'progress.json'
    complete = progress.exists() and json.loads(progress.read_text()).get('status') == 'complete'
    if complete and request.exists():
        request.unlink()
    if request.exists() and not complete:
        metadata = json.loads(request.read_text())
        checkpoint = Path(metadata['checkpoint'])
        manifest = json.loads((checkpoint / 'manifest.json').read_text())
        if not manifest.get('complete') or manifest['step'] != metadata['step']:
            raise RuntimeError('Continuation requested without a complete checkpoint.')
        if os.getenv('REPRO_AUTO_CONTINUE', '1') != '1' or not os.getenv('SLURM_JOB_ID'):
            print('Checkpoint ready. Resume with RESUME_FROM=' + str(checkpoint))
            return 75
        number = int(os.getenv('REPRO_CONTINUATION', '0')) + 1
        if number > int(os.getenv('REPRO_MAX_CONTINUATIONS', '100')):
            raise RuntimeError('Continuation limit reached; checkpoint remains intact.')
        env = dict(os.environ, RESUME_FROM=str(checkpoint), REPRO_CONTINUATION=str(number))
        if metadata.get('resume_kind') == 'singleset_mps':
            env['RESUME'] = '1'
        for key in ['REPRO_JOB_END_EPOCH', 'WT_JOB_END_EPOCH', 'SLURM_JOB_END_TIME']:
            env.pop(key, None)
        options = json.loads(os.getenv('REPRO_SBATCH_ARGS', '[]'))
        if not options:
            for key, flag in [('Partition', '--partition'), ('Account', '--account'),
                              ('QOS', '--qos'), ('TimeLimit', '--time')]:
                if info.get(key) not in (None, '(null)', 'N/A'):
                    options += [flag + '=' + info[key]]
        submission = subprocess.check_output(['sbatch', '--parsable', *options,
            '--dependency=afterok:' + os.environ['SLURM_JOB_ID'], '--export=ALL', str(args.script.resolve())],
            env=env, text=True).strip()
        (output / 'continuation_submission.txt').write_text(submission + '\n')
        print('Submitted continuation:', submission)
        return 0
    # Each memory measurement validates its own data, without external runs.
    if os.environ.get('CASE_ROOT', '').endswith('/Memory_Scaling'):
        subprocess.run([sys.executable, str(args.script.parent / 'analyze_single.py'), '--run', str(output)], check=True)
    if os.environ.get('CASE_ROOT', '').endswith('/21x21_multiGPU_scaling'):
        code_dir = Path(os.environ['CASE_ROOT'])/'code'
        ranks = os.getenv('EXPECTED_GPU_COUNT',os.getenv('SLURM_NTASKS','1'))
        for helper in ['analyze_memory.py','analyze_nocopy.py']:
            subprocess.run([sys.executable,str(code_dir/helper),'--directory',str(output),'--ranks',ranks],check=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
