#!/bin/bash
#SBATCH --job-name=amttn-native-probe
#SBATCH --account=cuhksz-shuaizhigang
#SBATCH --partition=8A100M80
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
export PYTHONPATH="$ROOT" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export RENO_GPU=0 RENO_LOG_LEVEL=30 RENO_MULTISET_CORE=python RENO_QN_BACKEND=python RENO_CONTRACTION_BACKEND=python
export MKL_THREADING_LAYER=SEQUENTIAL OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RENO_NUM_THREADS=1
"$PY" /org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp/scripts/verify_environment.py --expected-prefix /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env
cpu=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
taskset -c "$cpu" "$PY" -u "$ROOT/run.py" native --root "$ROOT" --chi 80 --steps 2 --probe \
  --initial-dir "$ROOT/curie-probe/initial_full" --output "$ROOT/native-probe80-$SLURM_JOB_ID.json"
