#!/bin/bash
set -euo pipefail
source /curie-home/zengjj/renormalizer-cpp-audit/amttn-mpi-host-20261207/curie_mpi_env.sh
export CUDA_VISIBLE_DEVICES=''
SOURCE_REPO=${RENO_TEST_REPO:-$SOURCE_REPO}
"$PY" "$DEV_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
sha256sum -c "$ROOT/CPU_VALIDATED_ENGINE.sha256"
engine=$(find "$ROOT/core-stage/renormalizer/_core" -name '_engine*.so' -print -quit)
for ranks in 1 4;do
  timeout 180 mpirun --oversubscribe --bind-to none -np "$ranks" "$PY" -u \
    "$SOURCE_REPO/scripts/amttn_multiset/rank_hash_seed.py" \
    "$SOURCE_REPO/scripts/amttn_multiset/check_mpi_host.py" --repo "$SOURCE_REPO" \
    --engine "$engine" --device -1 >"$ROOT/check-hash-$ranks-$SLURM_JOB_ID.log" 2>&1
done
