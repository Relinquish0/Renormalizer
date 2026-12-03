#!/bin/bash
#SBATCH --job-name=reno-fmo-arithmetic
#SBATCH --account=cuhksz-shuaizhigang
#SBATCH --partition=4V100,8V100V0,16V100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --qos=improper-gpu
#SBATCH --time=00:10:00
#SBATCH --output=/org/cuhksz-shuaizhigang/zengjj/reno-fmo-arithmetic-%j.log
set -euo pipefail
ROOT=/org/cuhksz-shuaizhigang/zengjj
REPO=$ROOT/Renormalizer-cpp
PY=$ROOT/renormalizer-cpp-gpu-env/bin/python
OUT=$ROOT/renormalizer-cpp-results/fmo-arithmetic-${SLURM_JOB_ID}
export CUDA_HOME=/opt/devtools/nvidia/cuda-12.4.1
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export RENO_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RENO_LOG_LEVEL=30 PYTHONHASHSEED=0 RENO_GPU_TDVP=reference RENO_QN_BACKEND=python RENO_ENV_STORAGE=host RENO_OE_PATH_CACHE=0 RENO_CONTRACTION_BACKEND=python
unset RENO_FP32 RENO_GPU
mkdir -p "$OUT"
cd "$OUT"
$PY "$REPO/scripts/verify_environment.py" --expected-prefix "$ROOT/renormalizer-cpp-gpu-env"
srun $PY "$REPO/scripts/replay_fmo_arithmetic.py" --trace "$ROOT/renormalizer-cpp-results/fmo-kernel-trace-3214101" --output "$OUT" > "$OUT/run.log" 2>&1
