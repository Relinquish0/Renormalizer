#!/bin/bash
set -euo pipefail
source /home/225010024/renormalizer-cpp-audit/amttn-multiset-20261205/wei_env.sh
"$PY" "$REPO/scripts/verify_environment.py" --expected-prefix "$ROOT/venv"
cpu=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
mode=$1;chi=$2;steps=${3:-100};n=${4:-25};d=${5:-128}
if [[ $mode == freeze ]];then
    taskset -c "$cpu" "$PY" -u "$ROOT/run.py" freeze --root "$ROOT" --chi "$chi" --n "$n" --d "$d" --allow-other-gpu
else
    mkdir -p "$ROOT/results/$SLURM_JOB_ID"
    for software in $mode;do
        taskset -c "$cpu" "$PY" -u "$ROOT/run.py" "$software" --root "$ROOT" --chi "$chi" --n "$n" --d "$d" \
            --steps "$steps" --allow-other-gpu --output "$ROOT/results/$SLURM_JOB_ID/$software-n$n-d$d-chi$chi.json"
    done
fi
