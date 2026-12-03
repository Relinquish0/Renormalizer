#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/curie-home/zengjj/renormalizer-core-%j.log
set -euo pipefail
cd /curie-home/zengjj/Renormalizer-cpp
export CUDA_VISIBLE_DEVICES= RENO_LOG_LEVEL=30 PYTHONHASHSEED=0
export RENO_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=/curie-home/zengjj/.conda/envs/renormalizer-cpp/bin/python
$PY scripts/verify_environment.py --expected-prefix /curie-home/zengjj/.conda/envs/renormalizer-cpp
srun --cpu-bind=cores $PY -m pytest -q renormalizer/_core/tests/test_contraction.py
export RENO_CONTRACTION_BACKEND=native
srun --cpu-bind=cores $PY -m pytest -q renormalizer/mps/tests/test_backend.py renormalizer/lib/tests/test_krylov.py renormalizer/mps/tests/test_evolve.py -k 'test_tolerances or test_expm or test_tdvp_ps or test_tdvp_ps2'
for threads in 1 4; do
    export RENO_NUM_THREADS=$threads OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads
    export OPENBLAS_NUM_THREADS=$threads NUMEXPR_NUM_THREADS=$threads
    srun --cpu-bind=cores $PY scripts/benchmark_core.py --output /curie-home/zengjj/renormalizer-cpp-audit/core-${SLURM_JOB_ID}-t${threads}.json
done
