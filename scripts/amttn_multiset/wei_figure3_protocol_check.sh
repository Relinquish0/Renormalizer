#!/bin/bash
set -euo pipefail
source /home/225010024/renormalizer-cpp-audit/figure3-mpi-host-20261207/wei_figure3_env.sh
engine=$(find "$ROOT/core-stage/renormalizer/_core" -name '_engine*.so' -print -quit)
base="$ROOT/protocol-gpu/$SLURM_JOB_ID";mkdir -p "$base"
nvidia-smi >"$base/hardware.txt"
for ranks in 1 2 4;do
  for mode in python cpp;do
    "$PY" "$SOURCE_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
    timeout 600 mpirun --oversubscribe --bind-to none -np "$ranks" "$PY" -u \
      "$SOURCE_REPO/scripts/amttn_multiset/run_paper_figure3.py" "$mode" --repo "$SOURCE_REPO" \
      --reference "$ROOT/reference/source" --engine "$engine" --output "$base/$mode-g$ranks" \
      --expected-prefix "$DEV_PREFIX" --side 2 --d 2 --chi 4 --steps 2 --dt .02 --functional-check \
      >"$base/$mode-g$ranks.log" 2>&1
  done
done
"$PY" "$SOURCE_REPO/scripts/amttn_multiset/validate_paper_figure3.py" "$base" >"$base/validation.log" 2>&1
