#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/curie-home/zengjj/renormalizer-qn-%j.log
set -euo pipefail
REPO=/curie-home/zengjj/Renormalizer-cpp
PY=/curie-home/zengjj/.conda/envs/renormalizer-cpp/bin/python
cd "$REPO"
export CUDA_VISIBLE_DEVICES= RENO_LOG_LEVEL=30 PYTHONHASHSEED=0
export RENO_CONTRACTION_BACKEND=python RENO_OE_PATH_CACHE=1 RENO_QN_BACKEND=native
export RENO_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
$PY scripts/verify_environment.py --expected-prefix /curie-home/zengjj/.conda/envs/renormalizer-cpp
$PY -c 'from renormalizer._core.qn import qn_native_available; assert qn_native_available()'
mkdir -p /curie-home/zengjj/renormalizer-cpp-audit/qn-tests-${SLURM_JOB_ID}
cd /curie-home/zengjj/renormalizer-cpp-audit/qn-tests-${SLURM_JOB_ID}
srun --cpu-bind=cores $PY -m pytest -q "$REPO/renormalizer/_core/tests/test_qn.py" "$REPO/renormalizer/_core/tests/test_contraction.py"
srun --cpu-bind=cores $PY -m pytest -q "$REPO/renormalizer/tn/tests/test_evolve.py" "$REPO/renormalizer/tn/tests/test_tn.py" "$REPO/renormalizer/mps/tests/test_evolve.py" -k 'test_tdvp_ps or test_tdvp_ps2 or test_ttno or test_ttns or test_push_cano or test_from_mps or test_apply or test_compress or test_save_load'
if [ "${RENO_VALIDATE_ONLY:-0}" = "1" ]; then exit 0; fi
cd "$REPO"
for threads in 1 4; do
    export RENO_NUM_THREADS=$threads OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads
    export OPENBLAS_NUM_THREADS=$threads NUMEXPR_NUM_THREADS=$threads
    srun --cpu-bind=cores $PY scripts/benchmark_qn.py --output /curie-home/zengjj/renormalizer-cpp-audit/qn-${SLURM_JOB_ID}-t${threads}.json
done
