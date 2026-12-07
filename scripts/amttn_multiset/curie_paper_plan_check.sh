#!/bin/bash
set -euo pipefail
source /curie-home/zengjj/renormalizer-cpp-audit/amttn-mpi-host-20261207/curie_mpi_env.sh
FIG=/curie-home/zengjj/renormalizer-cpp-audit/figure3-mpi-host-20261207
export CUDA_VISIBLE_DEVICES=''
"$PY" "$DEV_REPO/scripts/verify_environment.py" --expected-prefix "$DEV_PREFIX"
engine=$(find "$FIG/core-stage/renormalizer/_core" -name '_engine*.so' -print -quit)
"$PY" "$FIG/repo/scripts/amttn_multiset/check_paper_plan.py" --engine "$engine" --repo "$FIG/repo" --output "$FIG/full-plan-$SLURM_JOB_ID.json"
