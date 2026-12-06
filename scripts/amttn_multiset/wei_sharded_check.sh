#!/bin/bash
set -euo pipefail
source /home/225010024/renormalizer-cpp-audit/amttn-set-sharded-20261206/wei_sharded_env.sh
"$PY" "$REPO/scripts/verify_environment.py" --expected-prefix "$ROOT/venv"
cpu=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
nvidia-smi topo -m
taskset -c "$cpu" "$PY" -m pytest -x -q "$REPO/renormalizer/_core/tests/test_ms_ttns_sharded.py" \
    "$REPO/renormalizer/_core/tests/test_engine.py"
