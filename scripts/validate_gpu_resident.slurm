#!/bin/bash
#SBATCH --job-name=reno-gpu-resident
#SBATCH --account=cuhksz-shuaizhigang
#SBATCH --partition=4V100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --qos=improper-gpu
#SBATCH --time=00:25:00
#SBATCH --output=/org/cuhksz-shuaizhigang/zengjj/reno-resident-%j.log
set -euo pipefail
REPO=/org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp
PY=/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env/bin/python
export CUDA_HOME=/opt/devtools/nvidia/cuda-12.4.1
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export RENO_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RENO_LOG_LEVEL=30 PYTHONHASHSEED=0 RENO_QN_BACKEND=native RENO_CONTRACTION_BACKEND=python RENO_ENV_STORAGE=device
export RENO_GPU_TDVP=reference RENO_GPU_QN=host
unset RENO_GPU_QN_MIN_ELEMENTS RENO_FP32 RENO_GPU
cd "$REPO"
$PY scripts/verify_environment.py --expected-prefix /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env
$PY -c 'from renormalizer.mps.backend import USE_GPU; assert USE_GPU'
mkdir -p /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/resident-tests-${SLURM_JOB_ID}
cd /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/resident-tests-${SLURM_JOB_ID}
srun $PY -m pytest -x -q "$REPO/renormalizer/mps/tests/test_gpu_resident.py"
srun $PY -m pytest -x -q "$REPO/renormalizer/tn/tests/test_evolve.py" -k 'test_tdvp_ps or test_save_load'
cd "$REPO"
if [ "${RENO_VALIDATE_ONLY:-0}" = "1" ]; then exit 0; fi
srun $PY scripts/benchmark_gpu_resident.py --output /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/resident-${SLURM_JOB_ID}.json
