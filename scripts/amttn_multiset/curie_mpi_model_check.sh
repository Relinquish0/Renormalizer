#!/bin/bash
set -euo pipefail
source /curie-home/zengjj/renormalizer-cpp-audit/amttn-mpi-host-20261207/curie_mpi_env.sh
SOURCE_REPO=${RENO_TEST_REPO:?Pass a frozen source directory}
export CUDA_VISIBLE_DEVICES=''
"$PY" "$DEV_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
engine=$(find "$ROOT/core-stage/renormalizer/_core" -name '_engine*.so' -print -quit)
for ranks in 1 4;do
  name=one;if [[ $ranks == 4 ]];then name=four;fi
  timeout 180 mpirun --oversubscribe --bind-to none -np "$ranks" "$PY" -u \
    "$SOURCE_REPO/scripts/amttn_multiset/run_mpi_host.py" --repo "$SOURCE_REPO" --engine "$engine" \
    --initial-root "$ROOT" --output "$ROOT/cpu-import-$SLURM_JOB_ID/$name" --chi 4 --n 4 --d 2 --steps 3 --device cpu \
    >"$ROOT/check-import-$ranks-$SLURM_JOB_ID.log" 2>&1
done
"$PY" "$SOURCE_REPO/scripts/amttn_multiset/validate_mpi_host.py" "$ROOT/cpu-import-$SLURM_JOB_ID" \
  --initial "$ROOT/initial-n4-d2-chi4" --cpu >"$ROOT/check-import-compare-$SLURM_JOB_ID.log" 2>&1
