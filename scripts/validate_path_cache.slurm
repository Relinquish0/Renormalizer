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
srun --cpu-bind=cores $PY -m pytest -q renormalizer/mps/tests/test_path_cache.py
srun --cpu-bind=cores $PY -m pytest -q renormalizer/tn/tests/test_evolve.py renormalizer/tn/tests/test_tn.py renormalizer/mps/tests/test_evolve.py -k 'not thermalprop and not test_gs_holstein and not test_tdvp_cmf and not test_ofs and not test_pc'
for threads in 1 4; do
    export RENO_NUM_THREADS=$threads OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads
    export OPENBLAS_NUM_THREADS=$threads NUMEXPR_NUM_THREADS=$threads
    srun --cpu-bind=cores $PY scripts/benchmark_path_cache.py --output /curie-home/zengjj/renormalizer-cpp-audit/path-${SLURM_JOB_ID}-t${threads}.json
done
