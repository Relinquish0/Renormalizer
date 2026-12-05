#!/bin/bash
set -euo pipefail
export AMTTN_MANAGED_ALLOC=1
source /home/225010024/renormalizer-cpp-audit/amttn-multiset-20261205/wei_env.sh
"$PY" "$REPO/scripts/verify_environment.py" --expected-prefix "$ROOT/venv"
cpu=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
taskset -c "$cpu" "$PY" "$ROOT/managed_probe.py"
taskset -c "$cpu" "$PY" -m pytest -q "$REPO/renormalizer/_core/tests/test_ms_ttns_engine.py" "$REPO/renormalizer/_core/tests/test_ttns_engine.py"
bash "$ROOT/wei_bench.sh" 'native pyttn python' 4 3 4 2
taskset -c "$cpu" "$PY" "$ROOT/validate.py" "$ROOT/results/$SLURM_JOB_ID" --initial "$ROOT/initial-n4-d2-chi4" --small
