#!/bin/bash
set -euo pipefail
source /curie-home/zengjj/renormalizer-cpp-audit/amttn-mpi-host-20261207/curie_mpi_env.sh
"$PY" "$DEV_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
sha256sum -c "${RENO_ENGINE_VALIDATION:-$ROOT/CPU_VALIDATED_ENGINE.sha256}"
base="$ROOT/results/$SLURM_JOB_ID${RENO_RUN_SUFFIX:-}";mkdir -p "$base"
revision=${RENO_GPU_DRIVER_REVISION:?Pass a frozen driver revision from the login node}
build_revision=${RENO_CORE_SOURCE_REVISION:-$(cat "$ROOT/core-stage/SOURCE_REVISION")}
SOURCE_REPO="$ROOT/frozen-source/$revision"
test -f "$SOURCE_REPO/scripts/amttn_multiset/run_mpi_host.py"
library=${RENO_ENGINE_LIBRARY:-$(find "$ROOT/core-stage/renormalizer/_core" -name '_engine*.so' -print -quit)}
engine="$base/$(basename "$library")";cp "$library" "$engine"
echo "$revision" >"$ROOT/SOURCE_REVISION";echo "$build_revision" >"$base/CORE_SOURCE_REVISION"
sha256sum "$engine" >"$base/engine.sha256"
nvidia-smi >"$base/hardware.txt";nvidia-smi topo -m >"$base/topology.txt"
export RENO_GPU_PEER_COPY=host
if [[ ${RENO_SKIP_REGRESSION:-0} != 1 ]];then
"$PY" "$SOURCE_REPO/scripts/amttn_multiset/run_pytest_isolated.py" --repo "$SOURCE_REPO" --engine "$engine" \
  -x -q "$DEV_REPO/renormalizer/_core/tests/test_ms_ttns_engine.py" \
  "$DEV_REPO/renormalizer/_core/tests/test_ttns_dynamic_krylov.py" \
  "$DEV_REPO/renormalizer/_core/tests/test_ttns_engine.py" \
  "$DEV_REPO/renormalizer/_core/tests/test_ms_ttns_sharded.py" \
  "$DEV_REPO/renormalizer/_core/tests/test_engine.py" >"$base/regression.log" 2>&1
fi
for ranks in 1 4;do
  timeout 600 mpirun --oversubscribe --bind-to none -np "$ranks" "$PY" -u \
    "$SOURCE_REPO/scripts/amttn_multiset/check_mpi_host.py" --repo "$SOURCE_REPO" --engine "$engine" --device 0 \
    >"$base/check-$ranks.log" 2>&1
done
"$PY" - "$base/check-4.log" <<'PY'
import json,sys
from pathlib import Path
rows=[json.loads(s) for s in Path(sys.argv[1]).read_text().splitlines() if s.startswith('{"rank":')]
assert len(rows)==4 and all(v['passed'] for v in rows)
assert {v['rank'] for v in rows}==set(range(4)) and {v['ranks'] for v in rows}=={4}
assert len({v['gpu_bus'] for v in rows})==4, 'MPI ranks must use distinct physical GPUs'
PY
failures=0
for ranks in 4 1;do
  name=four;if [[ $ranks == 1 ]];then name=one;fi
  for chi in 80 128;do
    "$PY" "$DEV_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
    if ! mpirun --oversubscribe --bind-to none -np "$ranks" "$PY" -u \
      "$SOURCE_REPO/scripts/amttn_multiset/run_mpi_host.py" --repo "$SOURCE_REPO" --engine "$engine" \
      --initial-root "$ROOT" --chi "$chi" --steps 5 --output "$base/chi$chi/$name" \
      >"$base/mpi-$ranks-chi$chi.log" 2>&1;then failures=$((failures+1));fi
  done
done
cpu=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
for chi in 80 128;do
  export RENO_GPU_PEER_COPY=host
  "$PY" "$DEV_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
  if ! taskset -c "$cpu" "$PY" -u "$SOURCE_REPO/scripts/amttn_multiset/run_resident_isolated.py" \
    --engine "$engine" --repo "$SOURCE_REPO" --root "$ROOT" --gpu-family A100 --gpus 4 --chi "$chi" --steps 5 \
    --output "$base/chi$chi/resident-four.json" >"$base/resident-chi$chi.log" 2>&1;then failures=$((failures+1));fi
done
if [[ $failures != 0 ]];then echo "Failed runs: $failures; no accepted memory/performance report";exit 1;fi
for chi in 80 128;do
  "$PY" "$DEV_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
  taskset -c "$cpu" "$PY" "$SOURCE_REPO/scripts/amttn_multiset/validate_mpi_host.py" "$base/chi$chi" \
    --initial "$ROOT/initial-n25-d128-chi$chi" --resident "$base/chi$chi/resident-four.json" >"$base/validate-chi$chi.log" 2>&1
done
"$PY" "$SOURCE_REPO/scripts/amttn_multiset/report_mpi_host.py" "$base/chi80" "$base/chi128" --output "$ROOT/final/host-vs-resident-five-steps"
