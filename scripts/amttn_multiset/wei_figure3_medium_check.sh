#!/bin/bash
# Functional validation at the real physical/bond dimensions, not a V100 point.
set -euo pipefail
source /home/225010024/renormalizer-cpp-audit/figure3-mpi-host-20261207/wei_figure3_env.sh
engine=$(find "$ROOT/core-stage/renormalizer/_core" -name '_engine*.so' -print -quit)
base="$ROOT/protocol-medium/$SLURM_JOB_ID";mkdir -p "$base"
nvidia-smi >"$base/hardware.txt"
for ranks in 1 2 4;do
  for mode in python cpp;do
    "$PY" "$SOURCE_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
    timeout 3600 mpirun --oversubscribe --bind-to none -np "$ranks" "$PY" -u \
      "$SOURCE_REPO/scripts/amttn_multiset/run_paper_figure3.py" "$mode" --repo "$SOURCE_REPO" \
      --reference "$ROOT/reference/source" --engine "$engine" --output "$base/$mode-g$ranks" \
      --expected-prefix "$DEV_PREFIX" --side 5 --d 8 --chi 64 --steps 2 --dt .1 --functional-check \
      >"$base/$mode-g$ranks.log" 2>&1
  done
done
"$PY" "$SOURCE_REPO/scripts/amttn_multiset/validate_paper_figure3.py" "$base" >"$base/validation.log" 2>&1
