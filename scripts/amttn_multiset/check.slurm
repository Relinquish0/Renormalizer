#!/bin/bash
#SBATCH --job-name=amttn-check
#SBATCH --account=cuhksz-shuaizhigang
#SBATCH --partition=8A100M80
#SBATCH --nodelist=8a100m80n01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --qos=improper-gpu
#SBATCH --time=02:00:00
set -euo pipefail
ROOT=/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/amttn-multiset-20261205
PY=/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env/bin/python
export CUDA_HOME=/opt/devtools/nvidia/cuda-12.4.1 MKLROOT=/opt/devtools/intel/oneapi/mkl/2024.2
export LD_LIBRARY_PATH="$ROOT:$ROOT/cutensor/lib:$MKLROOT/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPYCACHEPREFIX=/tmp/zengjj-amttn-pycache-20261205 PYTHONDONTWRITEBYTECODE=1
export RENO_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_THREADING_LAYER=SEQUENTIAL
export RENO_LOG_LEVEL=30 RENO_GPU=0 CUPY_ACCELERATORS=cub
"$PY" /org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp/scripts/verify_environment.py --expected-prefix /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env
DATA=${AMTTN_DATA_ROOT:-$ROOT}
extra=();if [[ ${2:-} == small ]];then extra=(--small);n=4;d=2;chi=4;else n=25;d=128;chi=$2;fi
"$PY" "$ROOT/validate.py" "$DATA/results/$1" --initial "$DATA/initial-n$n-d$d-chi$chi" "${extra[@]}"
