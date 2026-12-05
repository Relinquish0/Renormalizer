#!/bin/bash
set -euo pipefail
ROOT=/home/225010024/renormalizer-cpp-audit/ttns-workspace-20261205
REF=/home/225010024/renormalizer-cpp-audit/lattice5-matched-20261203
export SLURM_SUBMIT_DIR="$REF"
source "$REF/wei_env.sh"
export LD_LIBRARY_PATH="$REF/cutensor/lib:$LD_LIBRARY_PATH"
export MKL_THREADING_LAYER=SEQUENTIAL PYTHONPATH="$REF:$REF/deps"
PY=$ROOT/venv/bin/python
"$PY" "$ROOT/repo/scripts/verify_environment.py" --expected-prefix "$ROOT/venv"
core=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
mkdir -p "$ROOT/profile"
dest="$ROOT/profile/chi$1-$2-$SLURM_JOB_ID"
taskset -c "$core" "$CUDA_HOME/bin/nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --output="$dest" \
  "$PY" "$ROOT/capture_step.py" "$1" "$2"
"$CUDA_HOME/bin/nsys" stats --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum --format csv "$dest.nsys-rep" > "$dest-api.csv"
