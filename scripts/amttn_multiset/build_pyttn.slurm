#!/bin/bash
#SBATCH --job-name=amttn-pyttn-build
#SBATCH --account=cuhksz-shuaizhigang
#SBATCH --partition=8A100M80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --qos=improper-gpu
#SBATCH --time=01:30:00
set -euo pipefail
ROOT=/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/amttn-multiset-20261205
REPO=/org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp
PY=/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env/bin/python
export CUDA_HOME=/opt/devtools/nvidia/cuda-12.4.1
export MKLROOT=/opt/devtools/intel/oneapi/mkl/2024.2
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$ROOT:$ROOT/cutensor/lib:$MKLROOT/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export MKL_THREADING_LAYER=SEQUENTIAL OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RENO_NUM_THREADS=1 RENO_LOG_LEVEL=30
"$PY" "$REPO/scripts/verify_environment.py" --expected-prefix /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env
"$PY" "$ROOT/prepare_pyttn.py" "$ROOT"
"$PY" "$ROOT/prepare_python.py" "$ROOT"
g++ -shared -fPIC -O3 "$ROOT/matched.cpp" -o "$ROOT/libmatched.so" -L"$MKLROOT/lib" -Wl,-rpath,"$MKLROOT/lib" -lmkl_rt -lm -ldl
export CUTENSOR_ROOT_DIR="$ROOT/cutensor"
libs="$MKLROOT/lib/libmkl_intel_lp64.so;$MKLROOT/lib/libmkl_sequential.so;$MKLROOT/lib/libmkl_core.so;-lm;-ldl"
cmake -S "$ROOT/src" -B "$ROOT/pyttn-build" -DPython_EXECUTABLE="$PY" -DPYTHON_EXECUTABLE="$PY" \
  -DUSE_SPDLOG=OFF -DUSE_OPENMP=ON -DBLA_VENDOR=Intel10_64lp_seq -DMKLROOT="$MKLROOT" \
  -DBLAS_LIBRARIES="$libs" -DLAPACK_LIBRARIES="$libs" -DUSE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$ROOT/pyttn-stage" -DCMAKE_BUILD_TYPE=Release
cmake --build "$ROOT/pyttn-build" -j6
mv -f "$ROOT/pyttn-stage/ttnpp.so" "$ROOT/src/pyttn/ttnpp.so"
