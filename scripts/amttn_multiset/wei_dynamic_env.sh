ROOT=/home/225010024/renormalizer-cpp-audit/amttn-native-convergence-20261206
REPO=$ROOT/repo
PY=$ROOT/venv/bin/python
REF=/home/225010024/renormalizer-cpp-audit/lattice5-matched-20261203
export CUDA_HOME=/home/software/cuda/12.4 CUDA_PATH=/home/software/cuda/12.4
export MKLROOT=/home/share/software/oneapi/mkl/2025.1
export PATH="$CUDA_HOME/bin:$HOME/miniconda3/envs/pyttn/bin:$PATH"
export LD_LIBRARY_PATH="$REF/cutensor/lib:$MKLROOT/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD=/home/225010024/miniconda3/envs/reno/lib/libstdc++.so.6
if [[ ${AMTTN_MANAGED_ALLOC:-0} == 1 ]];then export LD_PRELOAD="$ROOT/managed_allocator.so:$LD_PRELOAD";fi
export PYTHONPATH="$ROOT/src:$ROOT" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export PYTHONPYCACHEPREFIX=/tmp/225010024-amttn-native-pycache NUMBA_CACHE_DIR=/tmp/225010024-amttn-native-numba
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RENO_NUM_THREADS=1
export MKL_THREADING_LAYER=SEQUENTIAL RENO_LOG_LEVEL=30 RENO_GPU=0 RENO_MULTISET_CORE=python
export RENO_QN_BACKEND=python RENO_CONTRACTION_BACKEND=python CUPY_ACCELERATORS=cub
unset RENO_FP32
