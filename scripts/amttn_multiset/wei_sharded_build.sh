#!/bin/bash
set -euo pipefail
source /home/225010024/renormalizer-cpp-audit/amttn-set-sharded-20261206/wei_sharded_env.sh
"$PY" "$REPO/scripts/verify_environment.py" --expected-prefix "$ROOT/venv"
cmake -S "$REPO/cpp" -B "$ROOT/core-build" -DPython_EXECUTABLE="$PY" -DRENO_BUILD_CUDA_ENGINE=ON \
    -DRENO_BLAS_LIBRARY="$MKLROOT/lib/libmkl_rt.so" -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_BUILD_TYPE=Release
cmake --build "$ROOT/core-build" -j2
cmake --install "$ROOT/core-build" --prefix "$ROOT/core-stage"
for library in "$ROOT/core-stage/renormalizer/_core/"*.so;do
    name=$(basename "$library")
    cp "$library" "$REPO/renormalizer/_core/$name.new"
    mv "$REPO/renormalizer/_core/$name.new" "$REPO/renormalizer/_core/$name"
done
g++ -shared -fPIC -O3 "$ROOT/managed_allocator.cpp" -I"$CUDA_HOME/include" -L"$CUDA_HOME/lib64" \
    -Wl,-rpath,"$CUDA_HOME/lib64" -lcudart -ldl -o "$ROOT/managed_allocator.so"
cpu=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
taskset -c "$cpu" "$PY" -m pytest -x -q "$REPO/renormalizer/_core/tests/test_ms_ttns_engine.py" \
    "$REPO/renormalizer/_core/tests/test_ttns_dynamic_krylov.py" "$REPO/renormalizer/_core/tests/test_ttns_engine.py"
