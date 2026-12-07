#!/bin/bash
# Continue the existing 100-step resident controls if their allocation was
# released between the completed four-GPU runs and the unstarted one-GPU runs.
set -euo pipefail
source /curie-home/zengjj/renormalizer-cpp-audit/amttn-set-sharded-a100-20261207/curie_sharded_env.sh
base="$ROOT/results/449276"
cpu=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)
for chi in 80 128;do
  directory="$base/chi$chi"
  state=$({ "$PY" - "$directory" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);four=json.loads((p/'4gpu-device.json').read_text())
assert four['status']=='completed' and len(four['evolution_seconds'])==100
one=p/'1gpu.json'
print(json.loads(one.read_text())['status'] if one.exists() else 'absent')
PY
  })
  if [[ $state == completed ]];then continue;fi
  if [[ $state != absent && $state != setup ]];then echo "Refusing to overwrite $state single-GPU data";exit 2;fi
  if [[ -f "$directory/1gpu.json" ]];then mv "$directory/1gpu.json" "$directory/1gpu-abandoned-setup-$SLURM_JOB_ID.json";fi
  (
    export AMTTN_MANAGED_ALLOC=1
    source "$ROOT/curie_sharded_env.sh"
    "$PY" "$REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
    taskset -c "$cpu" "$PY" -u "$ROOT/run_sharded.py" --root "$ROOT" --gpu-family A100 --gpus 1 \
      --chi "$chi" --steps 100 --n 25 --d 128 --output "$directory/1gpu.json"
  )
done
for chi in 80 128;do
  "$PY" "$REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
  taskset -c "$cpu" "$PY" "$ROOT/validate_sharded.py" "$base/chi$chi" --initial "$ROOT/initial-n25-d128-chi$chi"
done
"$PY" "$ROOT/report_sharded.py" "$base/chi80" "$base/chi128" --output "$ROOT/final/a100-one-vs-four-100-steps"
