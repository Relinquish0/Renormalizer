#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/curie-home/zengjj/renormalizer-path-cache-%j.log
set -euo pipefail
cd /curie-home/zengjj/Renormalizer-cpp
export CUDA_VISIBLE_DEVICES= RENO_LOG_LEVEL=30 PYTHONHASHSEED=0
export RENO_CONTRACTION_BACKEND=python RENO_OE_PATH_CACHE=1
export RENO_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=/curie-home/zengjj/.conda/envs/renormalizer-cpp/bin/python
$PY scripts/verify_environment.py --expected-prefix /curie-home/zengjj/.conda/envs/renormalizer-cpp
REPO=/curie-home/zengjj/Renormalizer-cpp
mkdir -p /curie-home/zengjj/renormalizer-cpp-audit/path-tests-${SLURM_JOB_ID}
cd /curie-home/zengjj/renormalizer-cpp-audit/path-tests-${SLURM_JOB_ID}
srun --cpu-bind=cores $PY -m pytest -q "$REPO/renormalizer/mps/tests/test_path_cache.py"
srun --cpu-bind=cores $PY -m pytest -q "$REPO/renormalizer/tn/tests/test_evolve.py" "$REPO/renormalizer/tn/tests/test_tn.py" "$REPO/renormalizer/mps/tests/test_evolve.py" -k 'test_tdvp_ps or test_tdvp_ps2 or test_ttno or test_ttns or test_push_cano or test_from_mps or test_apply or test_compress or test_save_load'
cd "$REPO"
for threads in 1 4; do
    export RENO_NUM_THREADS=$threads OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads
    export OPENBLAS_NUM_THREADS=$threads NUMEXPR_NUM_THREADS=$threads
    srun --cpu-bind=cores $PY scripts/benchmark_path_cache.py --output /curie-home/zengjj/renormalizer-cpp-audit/path-${SLURM_JOB_ID}-t${threads}.json
done
