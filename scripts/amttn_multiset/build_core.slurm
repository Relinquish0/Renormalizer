#!/bin/bash
#SBATCH --job-name=amttn-core-build
#SBATCH --account=cuhksz-shuaizhigang
#SBATCH --partition=8A100M80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --qos=improper-gpu
#SBATCH --time=00:25:00
set -euo pipefail
REPO=/org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp
ROOT=/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/amttn-multiset-20261205
PY=/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env/bin/python
export CUDA_HOME=/opt/devtools/nvidia/cuda-12.4.1
export PATH="$CUDA_HOME/bin:$PATH"
export MKLROOT=/opt/devtools/intel/oneapi/mkl/2024.2
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$MKLROOT/lib:${LD_LIBRARY_PATH:-}"
export RENO_LOG_LEVEL=30 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RENO_NUM_THREADS=1
"$PY" "$REPO/scripts/verify_environment.py" --expected-prefix /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env
cmake -S "$REPO/cpp" -B "$ROOT/core-build" -DPython_EXECUTABLE="$PY" \
    -DRENO_BUILD_CUDA_ENGINE=ON -DRENO_BLAS_LIBRARY="$MKLROOT/lib/libmkl_rt.so.2" \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release
cmake --build "$ROOT/core-build" -j2
cmake --install "$ROOT/core-build" --prefix "$ROOT/core-stage"
# Atomic replacement retains any old shared-library inode mapped by an
# independent initial-state preparation process.
test "$(realpath "$REPO/renormalizer/_core")" = /org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp/renormalizer/_core
for module in "$ROOT/core-stage/renormalizer/_core/"*.so; do
    mv -f "$module" "$REPO/renormalizer/_core/"
done
cd "$REPO"
cpu=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
taskset -c "$cpu" "$PY" -m pytest -x -q renormalizer/_core/tests/test_ms_ttns_engine.py renormalizer/_core/tests/test_ttns_engine.py
