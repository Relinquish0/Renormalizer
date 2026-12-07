#!/bin/bash
set -euo pipefail
source /curie-home/zengjj/renormalizer-cpp-audit/amttn-mpi-host-20261207/curie_mpi_env.sh
ROOT=/curie-home/zengjj/renormalizer-cpp-audit/figure3-mpi-host-20261207
SOURCE_REPO=$ROOT/repo
export CUDA_VISIBLE_DEVICES='' RENO_NO_GPU=1
engine=$(find "$ROOT/core-stage/renormalizer/_core" -name '_engine*.so' -print -quit)
base="$ROOT/protocol-cpu/$SLURM_JOB_ID";mkdir -p "$base"
for ranks in 1 2 4;do
  for mode in python cpp;do
    "$PY" "$DEV_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
    timeout 600 mpirun --oversubscribe --bind-to none -np "$ranks" "$PY" -u \
      "$SOURCE_REPO/scripts/amttn_multiset/run_paper_figure3.py" "$mode" --repo "$SOURCE_REPO" \
      --reference "$ROOT/reference/source" --engine "$engine" --output "$base/$mode-g$ranks" \
      --expected-prefix "$DEV_PREFIX" --side 2 --d 2 --chi 4 --steps 2 --dt .02 --cpu \
      >"$base/$mode-g$ranks.log" 2>&1
  done
done
"$PY" "$SOURCE_REPO/scripts/amttn_multiset/validate_paper_figure3.py" "$base" --cpu >"$base/validation.log" 2>&1
