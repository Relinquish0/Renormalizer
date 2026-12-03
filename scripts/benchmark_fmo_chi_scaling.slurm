#!/bin/bash
#SBATCH --job-name=reno-fmo-chi32-128
#SBATCH --account=cuhksz-shuaizhigang
#SBATCH --partition=4V100,8V100V0,16V100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --qos=improper-gpu
#SBATCH --time=06:00:00
#SBATCH --output=/org/cuhksz-shuaizhigang/zengjj/reno-fmo-chi-scaling-%j.log
set -euo pipefail
ROOT=/org/cuhksz-shuaizhigang/zengjj
REPO=$ROOT/Renormalizer-cpp
RESULT=$ROOT/renormalizer-cpp-results/fmo-chi-scaling-${SLURM_JOB_ID}
export RENO_NATIVE_ARITHMETIC=reference FMO_NATIVE_STARTUP=0 FMO_REQUIRE_ALL_NATIVE=1 FMO_STEPS=250
mkdir -p "$RESULT"
status=0
for chi in 32 128; do
    printf 'Starting chi=%s on the same allocated V100\n' "$chi"
    if FMO_CHI="$chi" FMO_OUTPUT_ROOT="$RESULT/chi-$chi" bash "$REPO/scripts/benchmark_fmo_native.slurm"; then
        printf 'chi=%s: completed and accepted\n' "$chi" | tee -a "$RESULT/status.txt"
    else
        code=$?
        printf 'chi=%s: failed (exit=%s); inspect case logs\n' "$chi" "$code" | tee -a "$RESULT/status.txt"
        status=1
    fi
done
exit "$status"
