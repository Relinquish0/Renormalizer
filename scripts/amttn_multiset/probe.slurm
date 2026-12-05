#!/bin/bash
#SBATCH --job-name=amttn-probe
#SBATCH --account=cuhksz-shuaizhigang
#SBATCH --partition=8A100M80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --qos=improper-gpu
#SBATCH --time=00:10:00
set -euo pipefail
REPO=/org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp
PY=/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env/bin/python
export RENO_LOG_LEVEL=30 RENO_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_HOME=/opt/devtools/nvidia/cuda-12.4.1
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
"$PY" "$REPO/scripts/verify_environment.py" --expected-prefix /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env
nvidia-smi --query-gpu=name,memory.total,driver_version,pci.bus_id --format=csv
grep -m1 'model name' /proc/cpuinfo
"$PY" -c 'import cupy as cp; print(cp.__version__); print(cp.cuda.runtime.getDeviceCount()); print(cp.cuda.runtime.getDeviceProperties(0)["name"])'
