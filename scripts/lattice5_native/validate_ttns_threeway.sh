#!/bin/bash
set -euo pipefail
ROOT=/home/225010024/renormalizer-cpp-audit/ttns-threeway-20261205
CORE=/home/225010024/renormalizer-cpp-audit/ttns-sweep-20261205
REF=/home/225010024/renormalizer-cpp-audit/lattice5-matched-20261203
export SLURM_SUBMIT_DIR="$REF"
source "$REF/wei_env.sh"
export PYTHONPATH="$REF/deps" MKL_THREADING_LAYER=SEQUENTIAL
PY=$CORE/venv/bin/python
"$PY" "$CORE/repo/scripts/verify_environment.py" --expected-prefix "$CORE/venv"
for job in "$@"; do
    "$PY" "$ROOT/compare_ttns_threeway.py" "$ROOT/results/$job"
    for candidate in native pyttn; do
        "$PY" "$ROOT/state_ttns_threeway.py" "$ROOT/results/$job" --candidate "$candidate" \
          --initial-dir /home/225010024/renormalizer-cpp-audit/lattice5-rank20-20261203
    done
done
