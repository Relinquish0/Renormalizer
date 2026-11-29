"""Launch ranks using a matched MPI installation, or an explicitly selected srun."""
import argparse
import os
import shlex
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-n', '--ranks', type=int, required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    launcher = os.environ.get('REPRO_MPI_LAUNCHER', 'mpirun')
    executable = shutil.which(launcher)
    if executable is None:
        raise RuntimeError('No MPI launcher found. Activate the packaged environment or set REPRO_MPI_LAUNCHER=srun.')
    if os.path.basename(launcher) == 'srun':
        prefix = [executable, '--ntasks=' + str(args.ranks)]
        if os.getenv('SRUN_MPI_TYPE'):
            prefix += ['--mpi=' + os.environ['SRUN_MPI_TYPE']]
    else:
        prefix = [executable, '-n', str(args.ranks)]
    default_args = '' if os.path.basename(launcher) == 'srun' else '--bind-to none'
    prefix += shlex.split(os.environ.get('REPRO_MPI_ARGS', default_args))
    return subprocess.call(prefix + command)


if __name__ == '__main__':
    sys.exit(main())
