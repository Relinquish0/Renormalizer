#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:08:00
#SBATCH --output=/curie-home/zengjj/reno-native-fallback-%j.log
set -euo pipefail
REPO=/curie-home/zengjj/Renormalizer-cpp
PY=/curie-home/zengjj/.conda/envs/renormalizer-cpp/bin/python
export CUDA_VISIBLE_DEVICES= RENO_LOG_LEVEL=30 RENO_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RENO_GPU_TDVP=reference RENO_QN_BACKEND=python RENO_ENV_STORAGE=host RENO_CONTRACTION_BACKEND=python RENO_MULTISET_CORE=python
cd "$REPO"
$PY scripts/verify_environment.py --expected-prefix /curie-home/zengjj/.conda/envs/renormalizer-cpp
mkdir -p /curie-home/zengjj/renormalizer-cpp-audit/native-fallback-${SLURM_JOB_ID}
cd /curie-home/zengjj/renormalizer-cpp-audit/native-fallback-${SLURM_JOB_ID}
srun $PY -m pytest -q "$REPO/renormalizer/_core/tests/test_engine_fallback.py" "$REPO/renormalizer/tn/tests/test_multiset_ttn.py"
