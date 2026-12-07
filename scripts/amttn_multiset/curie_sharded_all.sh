#!/bin/bash
set -euo pipefail
source /curie-home/zengjj/renormalizer-cpp-audit/amttn-set-sharded-a100-20261207/curie_sharded_env.sh
# Packages are added only to the designated development environment.
"$PY" -m pip install --index-url https://pypi.org/simple 'numpy==1.24.3' 'cupy-cuda12x==12.3.0' \
    'fastrlock==0.8.2' 'networkx==2.8.8' 'nvidia-ml-py==13.615.71' 'cmake==3.28.4' >"$ROOT/install-gpu-packages.log"
"$PY" "$REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
nvidia-smi
nvidia-smi topo -m >"$ROOT/topology-$SLURM_JOB_ID.txt"
nvidia-smi --query-gpu=name,uuid,pci.bus_id,memory.total,driver_version --format=csv >"$ROOT/hardware-$SLURM_JOB_ID.csv"
cmake -S "$REPO/cpp" -B "$ROOT/core-build" -DPython_EXECUTABLE="$PY" -DRENO_BUILD_CUDA_ENGINE=ON \
    -DRENO_BLAS_LIBRARY="$DEV_PREFIX/lib/libmkl_rt.so" -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release
cmake --build "$ROOT/core-build" -j4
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
    "$REPO/renormalizer/_core/tests/test_ttns_dynamic_krylov.py" "$REPO/renormalizer/_core/tests/test_ttns_engine.py" \
    "$REPO/renormalizer/_core/tests/test_ms_ttns_sharded.py" "$REPO/renormalizer/_core/tests/test_engine.py" \
    >"$ROOT/tests-$SLURM_JOB_ID.log" 2>&1
base="$ROOT/results/$SLURM_JOB_ID";mkdir -p "$base"
run() {
    local chi=$1 gpus=$2 managed=$3 name=$4 steps=$5 n=$6 d=$7 out=$8
    (
        export AMTTN_MANAGED_ALLOC=$managed
        source "$ROOT/curie_sharded_env.sh"
        "$PY" "$REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX" || exit 2
        taskset -c "$cpu" "$PY" -u "$ROOT/run_sharded.py" --root "$ROOT" --gpu-family A100 --gpus "$gpus" \
            --chi "$chi" --steps "$steps" --n "$n" --d "$d" --output "$out/$name.json"
    )
}
four() {
    local chi=$1 steps=$2 n=$3 d=$4 out=$5
    if run "$chi" 4 0 4gpu-device "$steps" "$n" "$d" "$out";then return 0;else status=$?;fi
    if [[ $status != 86 ]];then return "$status";fi
    run "$chi" 4 1 4gpu-managed "$steps" "$n" "$d" "$out"
}
mkdir -p "$base/smoke"
four 4 3 4 2 "$base/smoke"
run 4 1 1 1gpu 3 4 2 "$base/smoke"
taskset -c "$cpu" "$PY" "$ROOT/validate_sharded.py" "$base/smoke" --initial "$ROOT/initial-n4-d2-chi4" --small
failures=0
# Prioritise the requested four-GPU experiments while all four A100s are held.
for chi in 80 128;do
    mkdir -p "$base/chi$chi"
    if ! four "$chi" 100 25 128 "$base/chi$chi";then failures=$((failures+1));fi
done
for chi in 80 128;do
    if ! run "$chi" 1 1 1gpu 100 25 128 "$base/chi$chi";then failures=$((failures+1));fi
done
if [[ $failures != 0 ]];then echo "Failed implementations: $failures; no accepted speedup report";exit 1;fi
for chi in 80 128;do
    taskset -c "$cpu" "$PY" "$ROOT/validate_sharded.py" "$base/chi$chi" --initial "$ROOT/initial-n25-d128-chi$chi"
done
"$PY" "$ROOT/report_sharded.py" "$base/chi80" "$base/chi128" --output "$ROOT/final/a100-one-vs-four-100-steps"
