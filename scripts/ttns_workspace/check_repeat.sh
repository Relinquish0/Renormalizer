#!/bin/bash
set -euo pipefail
ROOT=/home/225010024/renormalizer-cpp-audit/ttns-workspace-20261205
REF=/home/225010024/renormalizer-cpp-audit/lattice5-matched-20261203
export SLURM_SUBMIT_DIR="$REF"
source "$REF/wei_env.sh"
export PYTHONPATH="$REF/deps" MKL_THREADING_LAYER=SEQUENTIAL
PY=$ROOT/venv/bin/python
"$PY" "$ROOT/repo/scripts/verify_environment.py" --expected-prefix "$ROOT/venv"
for job in "$@"; do
    "$PY" "$ROOT/compare.py" "$ROOT/results/$job" --modes pyttn native
    "$PY" "$ROOT/state.py" "$ROOT/results/$job" --candidate native --reference pyttn \
        --initial-dir /home/225010024/renormalizer-cpp-audit/lattice5-rank20-20261203
done
