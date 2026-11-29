#!/usr/bin/env bash
#SBATCH --job-name=15x15_2mode
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --array=0-999%64
#SBATCH --mem=2G
#SBATCH --time=24:00:00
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
        if [[ -f "$SEARCH_DIR/worker.py" ]]; then CODE_DIR="$SEARCH_DIR"; break; fi
        if [[ -f "$SEARCH_DIR/code_multiGPUms/15x15_2mode/code/surface_hopping/worker.py" ]]; then CODE_DIR="$SEARCH_DIR/code_multiGPUms/15x15_2mode/code/surface_hopping"; break; fi
        if [[ -f "$SEARCH_DIR/code/surface_hopping/worker.py" ]]; then CODE_DIR="$SEARCH_DIR/code/surface_hopping"; break; fi
        if [[ -f "$SEARCH_DIR/surface_hopping/worker.py" ]]; then CODE_DIR="$SEARCH_DIR/surface_hopping"; break; fi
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
export OUTPUT_DIR="${OUTPUT_DIR:-$RESULT_DIR/surface_hopping/${SLURM_JOB_ID:-manual}}"
mkdir -p "$OUTPUT_DIR"
export OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
PYTHON="${PYTHON:-python3}"
REPRO_ENV="${REPRO_ENV:-$CASE_ROOT/../environment}"
source "$REPRO_ENV/activate.sh"
PYTHON="$REPRO_PYTHON"

# The production ensemble is 1000 batches x 1000 trajectories.
# SPADE_BINARY must point to the original Intel binary; gdb supplies its seeds.
export SPADE_CASE_ROOT="$CASE_ROOT"
export SPADE_RUN_ROOT="${SPADE_RUN_ROOT:-$RESULT_DIR/surface_hopping/${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}}"
export OUTPUT_DIR="$SPADE_RUN_ROOT"
mkdir -p "$RESULT_DIR"
flock "$RESULT_DIR/surface_hopping/.prepare.lock" "$PYTHON" "$CODE_DIR/prepare_inputs.py"
ulimit -s unlimited

mkdir -p "$OUTPUT_DIR"
cd "$OUTPUT_DIR"
exec "$PYTHON" "$REPRO_ENV/run_job.py" --script "$CODE_DIR/submit.slurm" -- "$PYTHON" -B "$CODE_DIR/worker.py" production --run "$SPADE_RUN_ROOT" --batch "${SLURM_ARRAY_TASK_ID:-0}" --threads "${SLURM_CPUS_PER_TASK:-1}"
