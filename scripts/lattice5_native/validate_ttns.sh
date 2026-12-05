#!/bin/bash
set -euo pipefail
ROOT=/home/225010024/renormalizer-cpp-audit/ttns-sweep-20261205
REF=/home/225010024/renormalizer-cpp-audit/lattice5-matched-20261203
export SLURM_SUBMIT_DIR="$REF"
source "$REF/wei_env.sh"
export PYTHONPATH="$REF/deps" MKL_THREADING_LAYER=SEQUENTIAL
PY=$ROOT/venv/bin/python
"$PY" "$ROOT/repo/scripts/verify_environment.py" --expected-prefix "$ROOT/venv"
for job in 523461 523462 523463 523464 523465 523466; do
    "$PY" "$ROOT/compare_ttns.py" "$ROOT/results/$job"
    "$PY" "$ROOT/state_check.py" "$ROOT/results/$job" \
      --initial-dir /home/225010024/renormalizer-cpp-audit/lattice5-rank20-20261203
done
