#!/bin/bash
#SBATCH --job-name=reno-fmo-native
#SBATCH --account=cuhksz-shuaizhigang
#SBATCH --partition=4V100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --qos=improper-gpu
#SBATCH --time=01:00:00
#SBATCH --output=/org/cuhksz-shuaizhigang/zengjj/reno-fmo-native-%j.log
set -euo pipefail
ROOT=/org/cuhksz-shuaizhigang/zengjj
REPO=$ROOT/Renormalizer-cpp
BASE=$ROOT/Renormalizer-cpp-baseline
PY=$ROOT/renormalizer-cpp-gpu-env/bin/python
REFPY=$ROOT/renormalizer-cpp-baseline-env/bin/python
OUT=${FMO_OUTPUT_ROOT:-$ROOT/renormalizer-cpp-results/fmo-native-${SLURM_JOB_ID}}
export CUDA_HOME=/opt/devtools/nvidia/cuda-12.4.1
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export RENO_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RENO_LOG_LEVEL=30 PYTHONHASHSEED=0 RENO_GPU_TDVP=reference RENO_QN_BACKEND=python RENO_ENV_STORAGE=host RENO_OE_PATH_CACHE=0 RENO_CONTRACTION_BACKEND=python
unset RENO_FP32 RENO_GPU
mkdir -p "$OUT/python" "$OUT/native"
cd "$OUT"
$REFPY "$BASE/scripts/verify_environment.py" --expected-prefix "$ROOT/renormalizer-cpp-baseline-env"
$PY "$REPO/scripts/verify_environment.py" --expected-prefix "$ROOT/renormalizer-cpp-gpu-env"
nvidia-smi > "$OUT/gpu.txt"
STEPS=${FMO_STEPS:-250}
CHI=${FMO_CHI:-64}
srun $REFPY "$REPO/scripts/benchmark_fmo_native.py" --mode python --example "$BASE/example/fmo.py" --output "$OUT/python" --initial "$OUT/initial.npz" --steps "$STEPS" --chi "$CHI" > "$OUT/python.log" 2>&1
srun $PY "$REPO/scripts/benchmark_fmo_native.py" --mode native --example "$BASE/example/fmo.py" --output "$OUT/native" --initial "$OUT/initial.npz" --steps "$STEPS" --chi "$CHI" --reference-startup-steps "${FMO_NATIVE_STARTUP:-0}" > "$OUT/native.log" 2>&1
if [ "$STEPS" -eq 250 ]; then
    if [ "${FMO_REQUIRE_ALL_NATIVE:-0}" -eq 1 ]; then
        $PY "$REPO/scripts/compare_fmo_native.py" "$OUT" --require-all-native --expected-chi "$CHI" > "$OUT/comparison.log"
    else
        $PY "$REPO/scripts/compare_fmo_native.py" "$OUT" --expected-chi "$CHI" > "$OUT/comparison.log"
    fi
fi
