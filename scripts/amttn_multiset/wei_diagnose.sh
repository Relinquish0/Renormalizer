#!/bin/bash
set -euo pipefail
source /home/225010024/renormalizer-cpp-audit/amttn-multiset-20261205/wei_env.sh
"$PY" "$REPO/scripts/verify_environment.py" --expected-prefix "$ROOT/venv"
cpu=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
nvidia-smi -q -d ECC
export CUDA_LAUNCH_BLOCKING=1
taskset -c "$cpu" compute-sanitizer --tool memcheck --error-exitcode 86 --show-backtrace yes \
    --log-file "$ROOT/pyttn-memcheck-$SLURM_JOB_ID.txt" "$PY" -u "$ROOT/diagnose_pyttn.py"
