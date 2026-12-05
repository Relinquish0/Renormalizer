#!/bin/bash
#SBATCH --job-name=amttn-multiset
#SBATCH --account=cuhksz-shuaizhigang
#SBATCH --partition=8A100M80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --qos=improper-gpu
#SBATCH --time=24:00:00
set -euo pipefail
ROOT=/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/amttn-multiset-20261205
REPO=/org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp
PY=/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env/bin/python
export CUDA_HOME=/opt/devtools/nvidia/cuda-12.4.1 MKLROOT=/opt/devtools/intel/oneapi/mkl/2024.2
export LD_LIBRARY_PATH="$ROOT:$ROOT/cutensor/lib:$MKLROOT/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$ROOT/src:$ROOT"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export PYTHONPYCACHEPREFIX=/tmp/zengjj-amttn-pycache-20261205
export NUMBA_CACHE_DIR=/tmp/zengjj-amttn-numba-20261205
export RENO_LOG_LEVEL=30 RENO_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MKL_THREADING_LAYER=SEQUENTIAL RENO_GPU=0 RENO_MULTISET_CORE=python RENO_CONTRACTION_BACKEND=python RENO_QN_BACKEND=python
export CUPY_ACCELERATORS=cub
unset RENO_FP32
"$PY" "$REPO/scripts/verify_environment.py" --expected-prefix /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env
cpu=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
mode=$1;chi=$2;steps=${3:-100};n=${4:-25};d=${5:-128}
DATA=${AMTTN_DATA_ROOT:-$ROOT}
mkdir -p "$DATA"
if [[ $mode == freeze ]]; then
    taskset -c "$cpu" "$PY" -u "$ROOT/run.py" freeze --root "$DATA" --chi "$chi" --n "$n" --d "$d"
else
    mkdir -p "$DATA/results/$SLURM_JOB_ID"
    for software in $mode; do
        taskset -c "$cpu" "$PY" -u "$ROOT/run.py" "$software" --root "$ROOT" --chi "$chi" --steps "$steps" --n "$n" --d "$d" \
            --initial-dir "$DATA/initial-n$n-d$d-chi$chi" --output "$DATA/results/$SLURM_JOB_ID/$software-n$n-d$d-chi$chi.json"
    done
fi
