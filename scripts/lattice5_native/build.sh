#!/bin/bash
# Build in a new development checkout, leaving the matched baseline untouched.
set -euo pipefail
ROOT=/home/225010024/renormalizer-cpp-audit/lattice5-native-20261204
export CUDA_HOME=/home/software/cuda/12.4
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:/home/share/software/oneapi/mkl/2025.1/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD=/home/225010024/miniconda3/envs/reno/lib/libstdc++.so.6
export MKL_THREADING_LAYER=SEQUENTIAL
PY=$ROOT/venv/bin/python
"$PY" "$ROOT/repo/scripts/verify_environment.py" --expected-prefix "$ROOT/venv"
/home/225010024/miniconda3/envs/pyttn/bin/cmake -S "$ROOT/repo/cpp" -B "$ROOT/build" \
  -DPython_EXECUTABLE="$PY" -DRENO_BUILD_CUDA_ENGINE=ON \
  -DRENO_BLAS_LIBRARY=/home/share/software/oneapi/mkl/2025.1/lib/libmkl_rt.so \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_BUILD_TYPE=Release
/home/225010024/miniconda3/envs/pyttn/bin/cmake --build "$ROOT/build" -j2
/home/225010024/miniconda3/envs/pyttn/bin/cmake --install "$ROOT/build" --prefix "$ROOT/repo"
