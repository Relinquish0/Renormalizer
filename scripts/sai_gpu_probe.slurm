#!/bin/bash
#SBATCH --job-name=reno-cpp-gpu-probe
#SBATCH --account=cuhksz-shuaizhigang
#SBATCH --partition=4V100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --qos=improper-gpu
#SBATCH --time=00:10:00
#SBATCH --output=/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-probe-%j.log
set -euo pipefail
REPO=/org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp
PY=/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env/bin/python
export CUDA_HOME=/opt/devtools/nvidia/cuda-12.4.1
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export RENO_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RENO_LOG_LEVEL=30 RENO_QN_BACKEND=python
cd "$REPO"
$PY scripts/verify_environment.py --expected-prefix /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env
srun $PY scripts/sai_gpu_probe.py --output /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/probe-${SLURM_JOB_ID}.json
