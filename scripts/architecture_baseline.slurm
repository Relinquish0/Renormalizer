#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/curie-home/zengjj/renormalizer-cpp-audit-%j.log
set -euo pipefail
cd /curie-home/zengjj/Renormalizer-cpp
export CUDA_VISIBLE_DEVICES= RENO_LOG_LEVEL=30 PYTHONHASHSEED=0
for threads in 1 4; do
    export RENO_NUM_THREADS=$threads OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads
    export OPENBLAS_NUM_THREADS=$threads NUMEXPR_NUM_THREADS=$threads
    /curie-home/zengjj/.conda/envs/renormalizer-cpp/bin/python scripts/verify_environment.py \
        --expected-prefix /curie-home/zengjj/.conda/envs/renormalizer-cpp
    srun --cpu-bind=cores /curie-home/zengjj/.conda/envs/renormalizer-cpp/bin/python \
        scripts/architecture_baseline.py \
        --output /curie-home/zengjj/renormalizer-cpp-audit/baseline-${SLURM_JOB_ID}-t${threads}.json
done
