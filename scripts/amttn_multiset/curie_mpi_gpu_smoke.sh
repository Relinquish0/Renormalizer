#!/bin/bash
set -euo pipefail
source /curie-home/zengjj/renormalizer-cpp-audit/amttn-mpi-host-20261207/curie_mpi_env.sh
SOURCE_REPO=${RENO_TEST_REPO:?Pass frozen source}
"$PY" "$DEV_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
sha256sum -c "$ROOT/CPU_VALIDATED_ENGINE.sha256"
base="$ROOT/two-gpu-smoke/$SLURM_JOB_ID";mkdir -p "$base"
library=$(find "$ROOT/core-stage/renormalizer/_core" -name '_engine*.so' -print -quit)
engine="$base/$(basename "$library")";cp "$library" "$engine"
for ranks in 1 2;do
  timeout 300 mpirun --oversubscribe --bind-to core -np "$ranks" "$PY" -u \
    "$SOURCE_REPO/scripts/amttn_multiset/check_mpi_host.py" --repo "$SOURCE_REPO" \
    --engine "$engine" --device 0 >"$base/check-$ranks.log" 2>&1
done
for ranks in 1 2;do
  name=one;if [[ $ranks == 2 ]];then name=four;fi
  timeout 300 mpirun --oversubscribe --bind-to core -np "$ranks" "$PY" -u \
    "$SOURCE_REPO/scripts/amttn_multiset/run_mpi_host.py" --repo "$SOURCE_REPO" --engine "$engine" \
    --initial-root "$ROOT" --output "$base/model/$name" --chi 4 --n 4 --d 2 --steps 3 \
    >"$base/model-$ranks.log" 2>&1
done
"$PY" "$DEV_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
"$PY" "$SOURCE_REPO/scripts/amttn_multiset/validate_mpi_host.py" "$base/model" \
  --initial "$ROOT/initial-n4-d2-chi4" --four-ranks 2 >"$base/comparison.log" 2>&1
