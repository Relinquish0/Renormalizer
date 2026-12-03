#!/bin/bash
#SBATCH --job-name=reno-singleset-core
#SBATCH --account=cuhksz-shuaizhigang
#SBATCH --partition=4V100,8V100V0,16V100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --qos=improper-gpu
#SBATCH --time=00:10:00
#SBATCH --output=/org/cuhksz-shuaizhigang/zengjj/reno-singleset-core-%j.log
set -euo pipefail
ROOT=/org/cuhksz-shuaizhigang/zengjj
REPO=$ROOT/Renormalizer-cpp
PY=$ROOT/renormalizer-cpp-gpu-env/bin/python
export CUDA_HOME=/opt/devtools/nvidia/cuda-12.4.1
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export RENO_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RENO_LOG_LEVEL=30 PYTHONHASHSEED=0 RENO_GPU_TDVP=reference RENO_QN_BACKEND=python RENO_ENV_STORAGE=host RENO_OE_PATH_CACHE=0 RENO_CONTRACTION_BACKEND=python RENO_NATIVE_ARITHMETIC=standard
unset RENO_FP32 RENO_GPU
cd "$REPO"
$PY scripts/verify_environment.py --expected-prefix "$ROOT/renormalizer-cpp-gpu-env"
$PY -c 'from renormalizer._core.engine import require, configure_reference_arithmetic; configure_reference_arithmetic(require().Context(0))'
mkdir -p "$ROOT/renormalizer-cpp-results/singleset-core-${SLURM_JOB_ID}"
cd "$ROOT/renormalizer-cpp-results/singleset-core-${SLURM_JOB_ID}"
srun $PY -m pytest -x -q "$REPO/renormalizer/_core/tests/test_engine.py" -k 'not multiset and not coupled'
srun $PY -m pytest -x -q "$REPO/renormalizer/_core/tests/test_reference_arithmetic.py"
