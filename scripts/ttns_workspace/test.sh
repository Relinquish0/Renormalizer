#!/bin/bash
set -euo pipefail
ROOT=/home/225010024/renormalizer-cpp-audit/ttns-workspace-20261205
export CUDA_HOME=/home/software/cuda/12.4
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:/home/share/software/oneapi/mkl/2025.1/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD=/home/225010024/miniconda3/envs/reno/lib/libstdc++.so.6
export MKL_THREADING_LAYER=SEQUENTIAL
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RENO_NUM_THREADS=1 PYTHONHASHSEED=0
export RENO_QN_BACKEND=python RENO_LOG_LEVEL=30
PY=$ROOT/venv/bin/python
cd "$ROOT/repo"
"$PY" scripts/verify_environment.py --expected-prefix "$ROOT/venv"
"$PY" -c 'from renormalizer._core.ttns import available; assert available()'
"$PY" -m pytest -x -q renormalizer/_core/tests/test_ttns_engine.py
"$PY" -m pytest -x -q renormalizer/_core/tests/test_engine.py \
  renormalizer/_core/tests/test_engine_fallback.py renormalizer/_core/tests/test_ttns_fallback.py \
  renormalizer/_core/tests/test_singleset_fallback.py -k 'not coupled and not group and not multiset'
