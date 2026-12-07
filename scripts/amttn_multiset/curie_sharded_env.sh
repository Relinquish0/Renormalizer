ROOT=/curie-home/zengjj/renormalizer-cpp-audit/amttn-set-sharded-a100-20261207
REPO=/curie-home/zengjj/Renormalizer-cpp
DEV_PREFIX=/curie-home/zengjj/.conda/envs/renormalizer-cpp
PY=$DEV_PREFIX/bin/python
export CUDA_HOME=/software/devtools/nvidia/cuda-12.4.1 CUDA_PATH=/software/devtools/nvidia/cuda-12.4.1 MKLROOT=$DEV_PREFIX
export PATH="$CUDA_HOME/bin:$DEV_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$DEV_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="$DEV_PREFIX/lib/libstdc++.so.6"
if [[ ${AMTTN_MANAGED_ALLOC:-0} == 1 ]];then export LD_PRELOAD="$ROOT/managed_allocator.so:$LD_PRELOAD";fi
export PYTHONPATH="$ROOT" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export PYTHONPYCACHEPREFIX=/tmp/zengjj-amttn-a100-pycache NUMBA_CACHE_DIR=/tmp/zengjj-amttn-a100-numba
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RENO_NUM_THREADS=1
export MKL_THREADING_LAYER=SEQUENTIAL RENO_LOG_LEVEL=30 RENO_GPU=0 RENO_MULTISET_CORE=python
export RENO_QN_BACKEND=python RENO_CONTRACTION_BACKEND=python CUPY_ACCELERATORS=cub
export RENO_GPU_PEER_COPY=host
unset RENO_FP32
