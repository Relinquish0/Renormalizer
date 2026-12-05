#!/bin/bash
set -euo pipefail
ROOT=/home/225010024/renormalizer-cpp-audit/ttns-observations-20261205
CORE=/home/225010024/renormalizer-cpp-audit/ttns-observations-20261205
REF=/home/225010024/renormalizer-cpp-audit/lattice5-matched-20261203
INITIAL=/home/225010024/renormalizer-cpp-audit/lattice5-rank20-20261203
export SLURM_SUBMIT_DIR="$REF"
source "$REF/wei_env.sh"
export LD_LIBRARY_PATH="$REF/cutensor/lib:$LD_LIBRARY_PATH"
export MKL_THREADING_LAYER=SEQUENTIAL
chi=$1
steps=${2:-20}
observe=${3:-0}
core=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
mkdir -p "$ROOT/results/$SLURM_JOB_ID"
for mode in python native pyttn; do
    export PYTHONPATH="$REF:$REF/deps"
    if [[ $mode == native ]]; then PY=$CORE/venv/bin/python; prefix=$CORE/venv; repo=$CORE/repo;
    else PY=$REF/venv/bin/python; prefix=$REF/venv; repo=$REF/repo; fi
    if [[ $mode == pyttn ]]; then export PYTHONPATH="$REF/src:$REF:$REF/deps"; fi
    "$PY" "$repo/scripts/verify_environment.py" --expected-prefix "$prefix"
    extra=()
    if [[ $observe == 1 ]]; then extra=(--observe-every-step); fi
    taskset -c "$core" "$PY" -u "$ROOT/run_ttns.py" "$mode" "$chi" --resident-populations --steps "$steps" \
      --reference-dir "$REF" --initial-dir "$INITIAL" \
      --output "$ROOT/results/$SLURM_JOB_ID/$mode-gpu-chi$chi.json" "${extra[@]}"
done
