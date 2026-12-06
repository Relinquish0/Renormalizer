#!/bin/bash
set -euo pipefail
source /home/225010024/renormalizer-cpp-audit/amttn-set-sharded-20261206/wei_sharded_env.sh
"$PY" "$REPO/scripts/verify_environment.py" --expected-prefix "$ROOT/venv"
"$PY" "$ROOT/report_sharded.py" "$ROOT/results/$1" "$ROOT/results/$2" --output "$ROOT/final/v100-one-vs-four-100-steps"
