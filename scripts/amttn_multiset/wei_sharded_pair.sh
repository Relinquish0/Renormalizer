#!/bin/bash
set -euo pipefail
R=/home/225010024/renormalizer-cpp-audit/amttn-set-sharded-20261206
cpu=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
chi=$1;steps=${2:-100};n=${3:-25};d=${4:-128};four_policy=${5:-device};output="$R/results/$SLURM_JOB_ID"
mkdir -p "$output"
run() {
    (
        export AMTTN_MANAGED_ALLOC=$2
        source "$R/wei_sharded_env.sh"
        "$PY" "$REPO/scripts/verify_environment.py" --expected-prefix "$ROOT/venv"
        taskset -c "$cpu" "$PY" -u "$ROOT/run_sharded.py" --root "$ROOT" --gpus "$1" \
            --chi "$chi" --steps "$steps" --n "$n" --d "$d" --output "$output/$3.json"
    )
}
failures=0
if ! run 1 1 1gpu;then failures=$((failures+1));fi
if [[ $four_policy == managed ]];then
    if ! run 4 1 4gpu-managed;then failures=$((failures+1));fi
elif run 4 0 4gpu-device;then :
else
    status=$?
    if [[ $status == 86 ]];then
        echo 'Resident four-GPU allocation failed; preserving it and testing managed placement with identical mathematics.'
        if ! run 4 1 4gpu-managed;then failures=$((failures+1));fi
    else
        echo "Four-GPU failure is not an allocation failure (exit $status); no allocator retry."
        failures=$((failures+1))
    fi
fi
if [[ $failures != 0 ]];then echo 'No accepted paired comparison';exit 1;fi
source "$R/wei_sharded_env.sh"
extra=();if [[ $n == 4 && $d == 2 ]];then extra=(--small);fi
taskset -c "$cpu" "$PY" "$ROOT/validate_sharded.py" "$output" --initial "$ROOT/initial-n$n-d$d-chi$chi" "${extra[@]}"
