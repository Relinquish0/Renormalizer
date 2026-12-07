#!/bin/bash
set -euo pipefail
source /curie-home/zengjj/renormalizer-cpp-audit/amttn-mpi-host-20261207/curie_mpi_env.sh
ROOT=/curie-home/zengjj/renormalizer-cpp-audit/figure3-mpi-host-20261207
SOURCE_REPO=$ROOT/repo
export CUDA_VISIBLE_DEVICES=''
export MPICC="$MPI_HOME/bin/mpicc"
"$PY" -m pip install --no-index --find-links "$ROOT/packages" --no-deps --no-build-isolation 'mpi4py==3.1.6' >"$ROOT/install-mpi4py.log" 2>&1
"$PY" "$DEV_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
cmake -S "$SOURCE_REPO/cpp" -B "$ROOT/core-build" -DPython_EXECUTABLE="$PY" \
  -DRENO_BUILD_CUDA_ENGINE=ON -DRENO_BUILD_MPI_ENGINE=ON -DRENO_BLAS_LIBRARY="$DEV_PREFIX/lib/libmkl_rt.so" \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" '-DCMAKE_CUDA_ARCHITECTURES=70;80' \
  -DMPI_CXX_COMPILER="$MPI_HOME/bin/mpicxx" -DCMAKE_BUILD_TYPE=Release
cmake --build "$ROOT/core-build" -j4
cmake --install "$ROOT/core-build" --prefix "$ROOT/core-stage"
echo "${RENO_BUILD_REVISION:?}" >"$ROOT/core-stage/SOURCE_REVISION"
engine=$(find "$ROOT/core-stage/renormalizer/_core" -name '_engine*.so' -print -quit)
for ranks in 1 2 4;do
  "$PY" "$DEV_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
  timeout 300 mpirun --oversubscribe --bind-to none -np "$ranks" "$PY" -u \
    "$SOURCE_REPO/scripts/amttn_multiset/check_mpi_mps.py" --engine "$engine" --repo "$SOURCE_REPO" \
    >"$ROOT/check-mps-cpu-$ranks-$SLURM_JOB_ID.log" 2>&1
done
