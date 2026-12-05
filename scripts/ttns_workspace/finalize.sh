#!/bin/bash
set -euo pipefail
ROOT=/home/225010024/renormalizer-cpp-audit/ttns-workspace-20261205
REF=/home/225010024/renormalizer-cpp-audit/lattice5-matched-20261203
export SLURM_SUBMIT_DIR="$REF"
source "$REF/wei_env.sh"
export PYTHONPATH="$REF/deps" MKL_THREADING_LAYER=SEQUENTIAL
PY=$ROOT/venv/bin/python
"$PY" "$ROOT/repo/scripts/verify_environment.py" --expected-prefix "$ROOT/venv"
for job in 523604 523605 523606; do "$PY" "$ROOT/compare.py" "$ROOT/results/$job"; done
for job in 523613 523614; do "$PY" "$ROOT/compare.py" "$ROOT/results/$job" --modes pyttn native; done
"$PY" "$ROOT/collect_repeats.py" "$ROOT" 523606 523613 523614
"$PY" "$ROOT/collect.py" "$ROOT" 523604 523605 523606 --repeat-jobs 523613 523614
"$ROOT/upstream-venv/bin/python" "$ROOT/upstream/scripts/verify_environment.py" --expected-prefix "$ROOT/upstream-venv"
"$ROOT/upstream-venv/bin/python" "$ROOT/plot.py" "$ROOT"
# Seal figure hashes as well as the accepted raw data and exact drivers.
"$PY" "$ROOT/collect.py" "$ROOT" 523604 523605 523606 --repeat-jobs 523613 523614
"$PY" "$ROOT/pack.py" "$ROOT"
