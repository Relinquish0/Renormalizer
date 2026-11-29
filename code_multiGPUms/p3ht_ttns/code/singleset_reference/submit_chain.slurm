#!/usr/bin/env bash
#SBATCH --job-name=p3ht_ttns
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --output=%x_%j.log
#
# Activate a Python environment with this project's dependencies before sbatch.
# GPU cases need CuPy; MPI cases also need a matching MPI/mpi4py installation.
# Set site-required account, partition, QoS or MPI options on the sbatch command.
# Resource requests above are defaults; override them on the sbatch command.
# Submit from the repository, case, or code directory. CODE_DIR is overridable.
# Simulation output goes to this case's result/ directory.
set -euo pipefail
SEARCH_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
if [[ -z "${CODE_DIR:-}" ]]; then
    while :; do
        if [[ -f "$SEARCH_DIR/run.py" ]]; then CODE_DIR="$SEARCH_DIR"; break; fi
        if [[ -f "$SEARCH_DIR/code_multiGPUms/p3ht_ttns/code/singleset_reference/run.py" ]]; then CODE_DIR="$SEARCH_DIR/code_multiGPUms/p3ht_ttns/code/singleset_reference"; break; fi
        if [[ -f "$SEARCH_DIR/code/singleset_reference/run.py" ]]; then CODE_DIR="$SEARCH_DIR/code/singleset_reference"; break; fi
        if [[ -f "$SEARCH_DIR/singleset_reference/run.py" ]]; then CODE_DIR="$SEARCH_DIR/singleset_reference"; break; fi
        if [[ "$SEARCH_DIR" == / ]]; then
            echo 'Cannot locate the code. Submit from the repository, case, or code directory, or set CODE_DIR.' >&2
            exit 2
        fi
        SEARCH_DIR="$(dirname "$SEARCH_DIR")"
    done
fi
export CODE_DIR="$(cd "$CODE_DIR" && pwd)"
export CASE_ROOT="$(cd "$CODE_DIR/../.." && pwd)"
export RESULT_DIR="$CASE_ROOT/result"
export PYTHONPATH="$CODE_DIR/source:$CODE_DIR/runtime:$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
SEARCH_DIR="$CASE_ROOT"
while [[ "$SEARCH_DIR" != / ]]; do
    if [[ -d "$SEARCH_DIR/renormalizer" && -f "$SEARCH_DIR/pyproject.toml" ]]; then
        export PYTHONPATH="$PYTHONPATH:$SEARCH_DIR"; break
    fi
    SEARCH_DIR="$(dirname "$SEARCH_DIR")"
done
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
export OUTPUT_DIR="${OUTPUT_DIR:-$RESULT_DIR/singleset_reference/${SLURM_JOB_ID:-manual}}"
mkdir -p "$OUTPUT_DIR"
export OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
PYTHON="${PYTHON:-python3}"
REPRO_ENV="${REPRO_ENV:-$CASE_ROOT/../environment}"
source "$REPRO_ENV/activate.sh"
PYTHON="$REPRO_PYTHON"

export MAX_BONDDIM="${MAX_BONDDIM:-64}"
export TREE_TYPE="${TREE_TYPE:-0}"
mkdir -p "$OUTPUT_DIR/Results"
# Original runner uses optimized mode to read CLI arguments: chi, dt (fs), nb, tree.
# dt=1 fs is the archived publication reference step.
mkdir -p "$OUTPUT_DIR"
cd "$OUTPUT_DIR"
exec "$PYTHON" "$REPRO_ENV/run_job.py" --script "$CODE_DIR/submit_chain.slurm" -- "$PYTHON" -O -u "$CODE_DIR/run.py" "$MAX_BONDDIM" 1 18 "$TREE_TYPE"
