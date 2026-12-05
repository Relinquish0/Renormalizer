#!/bin/bash
set -euo pipefail
source /home/225010024/renormalizer-cpp-audit/amttn-multiset-20261205/wei_env.sh
"$PY" "$REPO/scripts/verify_environment.py" --expected-prefix "$ROOT/venv"
cpu=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
if [[ ${AMTTN_MANAGED_ALLOC:-0} == 1 ]];then
    taskset -c "$cpu" "$PY" "$ROOT/managed_probe.py"
fi
bash "$ROOT/wei_bench.sh" 'native pyttn python' "$1" "${2:-100}"
taskset -c "$cpu" "$PY" "$ROOT/validate.py" "$ROOT/results/$SLURM_JOB_ID" --initial "$ROOT/initial-n25-d128-chi$1"
