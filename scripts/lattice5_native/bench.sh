#!/bin/bash
set -euo pipefail
ROOT=/home/225010024/renormalizer-cpp-audit/lattice5-native-20261204
REF=/home/225010024/renormalizer-cpp-audit/lattice5-matched-20261203
INITIAL=/home/225010024/renormalizer-cpp-audit/lattice5-rank20-20261203
export SLURM_SUBMIT_DIR="$REF"
source "$REF/wei_env.sh"
export LD_LIBRARY_PATH="$REF/cutensor/lib:$LD_LIBRARY_PATH"
export MKL_THREADING_LAYER=SEQUENTIAL
export PYTHONPATH="$REF:$REF/deps"
device=$1
chi=$2
steps=${3:-20}
verify=${4:-0}
if [[ $device == cpu ]]; then export CUDA_VISIBLE_DEVICES=""; fi
core=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
mkdir -p "$ROOT/results/$SLURM_JOB_ID"
if [[ $verify == 1 ]]; then modes=(native); else modes=(python native pyttn); fi
for mode in "${modes[@]}"; do
    extra=()
    export PYTHONPATH="$REF:$REF/deps"
    if [[ $mode == native ]]; then PY=$ROOT/venv/bin/python; prefix=$ROOT/venv; repo=$ROOT/repo;
    else PY=$REF/venv/bin/python; prefix=$REF/venv; repo=$REF/repo; fi
    if [[ $mode == pyttn ]]; then export PYTHONPATH="$REF/src:$REF:$REF/deps"; fi
    "$PY" "$repo/scripts/verify_environment.py" --expected-prefix "$prefix"
    if [[ $verify == 1 ]]; then extra=(--verify-local); fi
    taskset -c "$core" "$PY" -u "$ROOT/run.py" "$mode" "$device" "$chi" \
      --steps "$steps" --reference-dir "$REF" --initial-dir "$INITIAL" \
      --output "$ROOT/results/$SLURM_JOB_ID/$mode-$device-chi$chi.json" "${extra[@]}"
done
