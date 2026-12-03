#!/bin/bash
#SBATCH --job-name=reno-native-core
#SBATCH --account=cuhksz-shuaizhigang
#SBATCH --partition=4V100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --qos=improper-gpu
#SBATCH --time=00:20:00
#SBATCH --output=/org/cuhksz-shuaizhigang/zengjj/reno-native-core-%j.log
set -euo pipefail
REPO=/org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp
PY=/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env/bin/python
export CUDA_HOME=/opt/devtools/nvidia/cuda-12.4.1
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export RENO_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RENO_LOG_LEVEL=30 PYTHONHASHSEED=0 RENO_GPU_TDVP=reference RENO_QN_BACKEND=python RENO_ENV_STORAGE=host RENO_CONTRACTION_BACKEND=python RENO_MULTISET_CORE=python
unset RENO_FP32 RENO_GPU
cd "$REPO"
$PY scripts/verify_environment.py --expected-prefix /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env
$PY -c 'from renormalizer._core.engine import require; require()'
mkdir -p /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/native-tests-${SLURM_JOB_ID}
cd /org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/native-tests-${SLURM_JOB_ID}
srun $PY -m pytest -x -q "$REPO/renormalizer/_core/tests/test_engine.py"
srun $PY -m pytest -x -q "$REPO/renormalizer/tn/tests/test_multiset_ttn.py"
RENO_MULTISET_CORE=native RENO_MULTISET_DEVICES=0 srun $PY -m pytest -x -q "$REPO/renormalizer/tn/tests/test_multiset_ttn.py"
if [ "${SLURM_GPUS_ON_NODE:-1}" -gt 1 ]; then
    RENO_MULTISET_CORE=native RENO_MULTISET_DEVICES=0,1 srun $PY -m pytest -x -q "$REPO/renormalizer/tn/tests/test_multiset_ttn.py" -k 'linear_tree_matches or diagonal_blocks_match or shape_canonical'
fi
