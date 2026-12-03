#!/bin/bash
#SBATCH --job-name=reno-cpp-gpu-env
#SBATCH --account=cuhksz-shuaizhigang
#SBATCH --partition=4V100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --qos=improper-gpu
#SBATCH --time=00:20:00
#SBATCH --output=/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-%j.log
set -euo pipefail
REPO=/org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp
PY=/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env/bin/python
export CUDA_HOME=/opt/devtools/nvidia/cuda-12.4.1
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export RENO_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RENO_LOG_LEVEL=30 RENO_QN_BACKEND=python RENO_CONTRACTION_BACKEND=python PYTHONHASHSEED=0
cd "$REPO"
$PY scripts/verify_environment.py --expected-prefix /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env
$PY -c 'from renormalizer.mps.backend import USE_GPU; assert USE_GPU'
$PY -c 'from renormalizer._core.qn import qn_native_available; assert qn_native_available()'
mkdir -p /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/tests-${SLURM_JOB_ID}
cd /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/tests-${SLURM_JOB_ID}
srun $PY -m pytest -q "$REPO/renormalizer/_core/tests/test_qn.py" "$REPO/renormalizer/mps/tests/test_gpu_environ.py"
cd "$REPO"
srun $PY scripts/benchmark_gpu_environ.py --output /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/gpu-env-${SLURM_JOB_ID}.json
