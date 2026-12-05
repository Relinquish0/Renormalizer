#!/bin/bash
#SBATCH --job-name=amttn-cpu-check
#SBATCH --account=cuhksz-shuaizhigang
#SBATCH --partition=CPU-MISC
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --qos=rush-cpu
#SBATCH --time=00:20:00
set -euo pipefail
ROOT=/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/amttn-multiset-20261205
PY=/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env/bin/python
export CUDA_VISIBLE_DEVICES=""
export CUDA_HOME=/opt/devtools/nvidia/cuda-12.4.1 MKLROOT=/opt/devtools/intel/oneapi/mkl/2024.2
export LD_LIBRARY_PATH="$ROOT:$ROOT/cutensor/lib:$MKLROOT/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$ROOT/src:$ROOT"
export PYTHONPYCACHEPREFIX=/tmp/zengjj-amttn-pycache-20261205 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RENO_NUM_THREADS=1 MKL_THREADING_LAYER=SEQUENTIAL
export RENO_MULTISET_CORE=python RENO_LOG_LEVEL=30 RENO_QN_BACKEND=python RENO_CONTRACTION_BACKEND=python
unset RENO_GPU
"$PY" /org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp/scripts/verify_environment.py --expected-prefix /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env
cpu=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
if [[ $# -gt 0 ]];then
    taskset -c "$cpu" "$PY" "$ROOT/validate.py" "$ROOT/cpu-results/$1" --initial "$ROOT/initial-n4-d2-chi4" --small --cpu
    exit
fi
mkdir -p "$ROOT/cpu-results/$SLURM_JOB_ID"
for mode in python native pyttn; do
    taskset -c "$cpu" "$PY" -u "$ROOT/run.py" "$mode" --device cpu --root "$ROOT" --chi 4 --n 4 --d 2 --steps 3 \
        --output "$ROOT/cpu-results/$SLURM_JOB_ID/$mode-n4-d2-chi4.json"
done
taskset -c "$cpu" "$PY" "$ROOT/validate.py" "$ROOT/cpu-results/$SLURM_JOB_ID" \
    --initial "$ROOT/initial-n4-d2-chi4" --small --cpu
