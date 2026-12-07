#!/bin/bash
set -euo pipefail
source /curie-home/zengjj/renormalizer-cpp-audit/amttn-mpi-host-20261207/curie_mpi_env.sh
export CUDA_VISIBLE_DEVICES=''
"$PY" "$DEV_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
cmake -S "$SOURCE_REPO/cpp" -B "$ROOT/core-build" -DPython_EXECUTABLE="$PY" \
  -DRENO_BUILD_CUDA_ENGINE=ON -DRENO_BUILD_MPI_ENGINE=ON \
  -DRENO_BLAS_LIBRARY="$DEV_PREFIX/lib/libmkl_rt.so" \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" '-DCMAKE_CUDA_ARCHITECTURES=70;80' \
  -DMPI_CXX_COMPILER="$MPI_HOME/bin/mpicxx" -DCMAKE_BUILD_TYPE=Release
cmake --build "$ROOT/core-build" -j4
cmake --install "$ROOT/core-build" --prefix "$ROOT/core-stage"
echo "${RENO_BUILD_REVISION:?Pass the source revision from the login node}" >"$ROOT/core-stage/SOURCE_REVISION"
engine=$(find "$ROOT/core-stage/renormalizer/_core" -name '_engine*.so' -print -quit)
for ranks in 1 2 4;do
  "$PY" "$DEV_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
  timeout 180 mpirun --oversubscribe --bind-to none -np "$ranks" "$PY" -u \
    "$SOURCE_REPO/scripts/amttn_multiset/check_mpi_host.py" --repo "$SOURCE_REPO" \
    --engine "$engine" --device -1 >"$ROOT/check-cpu-$ranks-$SLURM_JOB_ID.log" 2>&1
done
initial=/curie-home/zengjj/renormalizer-cpp-audit/amttn-set-sharded-a100-20261207
for ranks in 1 4;do
  name=one;if [[ $ranks == 4 ]];then name=four;fi
  timeout 180 mpirun --oversubscribe --bind-to none -np "$ranks" "$PY" -u \
    "$SOURCE_REPO/scripts/amttn_multiset/run_mpi_host.py" --repo "$SOURCE_REPO" --engine "$engine" \
    --initial-root "$initial" --output "$ROOT/cpu-model-$SLURM_JOB_ID/$name" --chi 4 --n 4 --d 2 --steps 3 --device cpu \
    >"$ROOT/check-model-$ranks-$SLURM_JOB_ID.log" 2>&1
done
"$PY" "$SOURCE_REPO/scripts/amttn_multiset/validate_mpi_host.py" "$ROOT/cpu-model-$SLURM_JOB_ID" \
  --initial "$initial/initial-n4-d2-chi4" --cpu >"$ROOT/check-model-compare-$SLURM_JOB_ID.log" 2>&1
sha256sum "$engine" >"$ROOT/CPU_VALIDATED_ENGINE.sha256"
