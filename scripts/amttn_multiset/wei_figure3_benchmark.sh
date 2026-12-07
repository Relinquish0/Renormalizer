#!/bin/bash
# Dedicated same-node paper reproduction. Only 1, 2 and 4 active GPU ranks.
set -euo pipefail
source /home/225010024/renormalizer-cpp-audit/figure3-mpi-host-20261207/wei_figure3_env.sh
SOURCE_REPO="$ROOT/frozen-source/${RENO_CODE_REVISION:?}"
DEV_REPO="$ROOT/repo"
"$PY" "$DEV_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
sha256sum -c "$ROOT/VALIDATED_ENGINE.sha256"
base="$ROOT/results/$SLURM_JOB_ID";mkdir -p "$base"
library=$(find "$ROOT/core-stage/renormalizer/_core" -name '_engine*.so' -print -quit)
engine="$base/$(basename "$library")";cp "$library" "$engine"
cp "$ROOT/core-stage/SOURCE_REVISION" "$base/CORE_SOURCE_REVISION"
nvidia-smi >"$base/hardware.txt";nvidia-smi topo -m >"$base/topology.txt"
for ranks in 1 2 4;do
  for mode in python cpp;do
    "$PY" "$DEV_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
    mpirun --oversubscribe --bind-to none -np "$ranks" "$PY" -u \
      "$SOURCE_REPO/scripts/amttn_multiset/run_paper_figure3.py" "$mode" --repo "$SOURCE_REPO" \
      --reference "$ROOT/reference/source" --engine "$engine" --output "$base/$mode-g$ranks" \
      --expected-prefix "$DEV_PREFIX" >"$base/$mode-g$ranks.log" 2>&1
  done
done
"$PY" "$DEV_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
"$PY" "$SOURCE_REPO/scripts/amttn_multiset/validate_paper_figure3.py" "$base" >"$base/validation.log" 2>&1
"$PY" "$SOURCE_REPO/scripts/amttn_multiset/report_paper_figure3.py" "$base/comparison.json" \
  --output "$ROOT/final/figure3-python-cpp-1-2-4gpu"
