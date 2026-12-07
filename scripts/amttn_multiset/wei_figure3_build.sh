#!/bin/bash
set -euo pipefail
source /home/225010024/renormalizer-cpp-audit/figure3-mpi-host-20261207/wei_figure3_env.sh
"$PY" "$SOURCE_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
nvidia-smi >"$ROOT/preflight-hardware-$SLURM_JOB_ID.txt"
cmake -S "$SOURCE_REPO/cpp" -B "$ROOT/core-build-system" -DPython_EXECUTABLE="$PY" \
  -DRENO_BUILD_CUDA_ENGINE=ON -DRENO_BUILD_MPI_ENGINE=ON -DRENO_BLAS_LIBRARY="$MKLROOT/lib/libmkl_rt.so" \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ '-DCMAKE_CUDA_ARCHITECTURES=70;89' \
  -DMPI_CXX_COMPILER="$MPI_HOME/bin/mpicxx" -DCMAKE_BUILD_TYPE=Release
cmake --build "$ROOT/core-build-system" -j4
cmake --install "$ROOT/core-build-system" --prefix "$ROOT/core-stage"
echo "${RENO_BUILD_REVISION:?}" >"$ROOT/core-stage/SOURCE_REVISION"
engine=$(find "$ROOT/core-stage/renormalizer/_core" -name '_engine*.so' -print -quit)
for ranks in 1 2 4;do
  "$PY" "$SOURCE_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
  timeout 600 mpirun --oversubscribe --bind-to none -np "$ranks" "$PY" -u \
    "$SOURCE_REPO/scripts/amttn_multiset/check_mpi_mps.py" --repo "$SOURCE_REPO" --engine "$engine" --device 0 \
    >"$ROOT/check-qr-gpu-$ranks-$SLURM_JOB_ID.log" 2>&1
done
sha256sum "$engine" >"$ROOT/VALIDATED_ENGINE.sha256"
