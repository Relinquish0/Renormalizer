#!/bin/bash
#SBATCH --job-name=reno-fmo-all-native
#SBATCH --account=cuhksz-shuaizhigang
#SBATCH --partition=4V100,8V100V0,16V100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --qos=improper-gpu
#SBATCH --time=02:00:00
#SBATCH --output=/org/cuhksz-shuaizhigang/zengjj/reno-fmo-all-native-%j.log
set -euo pipefail
export RENO_NATIVE_ARITHMETIC=reference FMO_NATIVE_STARTUP=0 FMO_REQUIRE_ALL_NATIVE=1 FMO_STEPS=250
exec bash /org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp/scripts/benchmark_fmo_native.slurm
