#!/bin/bash
set -euo pipefail
source /home/225010024/renormalizer-cpp-audit/amttn-native-convergence-20261206/wei_dynamic_env.sh
"$PY" "$REPO/scripts/verify_environment.py" --expected-prefix "$ROOT/venv"
if [[ ${1:-core} == pyttn ]];then
    "$PY" "$ROOT/prepare_original_pyttn.py" "$ROOT"
    export CUTENSOR_ROOT_DIR="$REF/cutensor"
    libs="$MKLROOT/lib/libmkl_intel_lp64.so;$MKLROOT/lib/libmkl_sequential.so;$MKLROOT/lib/libmkl_core.so;-lm;-ldl"
    cmake -S "$ROOT/src" -B "$ROOT/pyttn-build" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
        -DPython_EXECUTABLE="$PY" -DPYTHON_EXECUTABLE="$PY" -DUSE_CUDA=ON -DUSE_SPDLOG=OFF -DUSE_OPENMP=ON \
        -DBLA_VENDOR=Intel10_64lp_seq -DMKLROOT="$MKLROOT" -DBLAS_LIBRARIES="$libs" -DLAPACK_LIBRARIES="$libs" \
        -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=70 \
        -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$ROOT/src/pyttn" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$ROOT/pyttn-build" -j6
    "$PY" "$ROOT/prepare_original_pyttn.py" "$ROOT"
else
    cmake -S "$REPO/cpp" -B "$ROOT/core-build" -DPython_EXECUTABLE="$PY" -DRENO_BUILD_CUDA_ENGINE=ON \
        -DRENO_BLAS_LIBRARY="$MKLROOT/lib/libmkl_rt.so" -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
        -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_BUILD_TYPE=Release
    cmake --build "$ROOT/core-build" -j2
    cmake --install "$ROOT/core-build" --prefix "$REPO"
    g++ -shared -fPIC -O3 "$ROOT/managed_allocator.cpp" -I"$CUDA_HOME/include" -L"$CUDA_HOME/lib64" \
        -Wl,-rpath,"$CUDA_HOME/lib64" -lcudart -ldl -o "$ROOT/managed_allocator.so"
    cpu=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
    taskset -c "$cpu" "$PY" -m pytest -x -q "$REPO/renormalizer/_core/tests/test_ttns_dynamic_krylov.py" \
        "$REPO/renormalizer/_core/tests/test_ms_ttns_engine.py" "$REPO/renormalizer/_core/tests/test_ttns_engine.py" \
        "$REPO/renormalizer/_core/tests/test_engine.py"
fi
