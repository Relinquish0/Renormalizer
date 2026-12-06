#!/bin/bash
set -euo pipefail
source /home/225010024/renormalizer-cpp-audit/amttn-native-convergence-20261206/wei_dynamic_env.sh
"$PY" "$REPO/scripts/verify_environment.py" --expected-prefix "$ROOT/venv"
cpu=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
chi=$1;steps=${2:-100};n=${3:-25};d=${4:-128}
output="$ROOT/results/$SLURM_JOB_ID";mkdir -p "$output"
failures=0
for mode in native python pyttn;do
    if ! taskset -c "$cpu" "$PY" -u "$ROOT/run_original_convergence.py" "$mode" --root "$ROOT" \
        --chi "$chi" --steps "$steps" --n "$n" --d "$d" --allow-other-gpu \
        --output "$output/$mode-n$n-d$d-chi$chi.json";then failures=$((failures+1));fi
done
if [[ $failures != 0 ]];then echo "Failed implementations: $failures; no accepted comparison";exit 1;fi
extra=();if [[ $n == 4 && $d == 2 ]];then extra=(--small);fi
taskset -c "$cpu" "$PY" "$ROOT/validate_original_convergence.py" "$output" \
    --initial "$ROOT/initial-n$n-d$d-chi$chi" "${extra[@]}"
