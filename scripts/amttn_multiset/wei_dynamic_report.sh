#!/bin/bash
set -euo pipefail
source /home/225010024/renormalizer-cpp-audit/amttn-native-convergence-20261206/wei_dynamic_env.sh
"$PY" "$REPO/scripts/verify_environment.py" --expected-prefix "$ROOT/venv"
"$PY" "$ROOT/summarize.py" "$ROOT/results/$1" "$ROOT/results/$2" --output "$ROOT/final/v100-native-convergence-100-steps"
