#!/bin/bash
set -euo pipefail
source /home/225010024/renormalizer-cpp-audit/amttn-multiset-20261205/wei_env.sh
"$PY" "$REPO/scripts/verify_environment.py" --expected-prefix "$ROOT/venv"
extra=();name=v100-100-step-comparison
if [[ ${3:-full} == short ]];then extra=(--short);name=v100-2-step-validation;fi
"$PY" "$ROOT/summarize.py" "$ROOT/results/$1" "$ROOT/results/$2" --output "$ROOT/final/$name" "${extra[@]}"
