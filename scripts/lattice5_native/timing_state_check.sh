#!/bin/bash
set -euo pipefail
ROOT=/home/225010024/renormalizer-cpp-audit/lattice5-native-20261204
REF=/home/225010024/renormalizer-cpp-audit/lattice5-matched-20261203
export SLURM_SUBMIT_DIR="$REF"
source "$REF/wei_env.sh"
export PYTHONPATH="$REF/deps"
PY=$ROOT/venv/bin/python
"$PY" "$ROOT/repo/scripts/verify_environment.py" --expected-prefix "$ROOT/venv"
for job in 523100 523101 523102 523103; do
    "$PY" "$ROOT/state_check.py" "$ROOT/results/$job" \
      --initial-dir /home/225010024/renormalizer-cpp-audit/lattice5-rank20-20261203
done
"$PY" "$ROOT/analyse.py" "$ROOT/results" --timing
