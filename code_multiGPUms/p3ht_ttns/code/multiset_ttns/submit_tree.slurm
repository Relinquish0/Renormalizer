#!/usr/bin/env bash
#SBATCH --job-name=p3ht_ttns
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --mem=256G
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
        if [[ -f "$SEARCH_DIR/run_dynamics_ttn.py" ]]; then CODE_DIR="$SEARCH_DIR"; break; fi
        if [[ -f "$SEARCH_DIR/code_multiGPUms/p3ht_ttns/code/multiset_ttns/run_dynamics_ttn.py" ]]; then CODE_DIR="$SEARCH_DIR/code_multiGPUms/p3ht_ttns/code/multiset_ttns"; break; fi
        if [[ -f "$SEARCH_DIR/code/multiset_ttns/run_dynamics_ttn.py" ]]; then CODE_DIR="$SEARCH_DIR/code/multiset_ttns"; break; fi
        if [[ -f "$SEARCH_DIR/multiset_ttns/run_dynamics_ttn.py" ]]; then CODE_DIR="$SEARCH_DIR/multiset_ttns"; break; fi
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
export OUTPUT_DIR="${OUTPUT_DIR:-$RESULT_DIR/multiset_ttns/${SLURM_JOB_ID:-manual}}"
mkdir -p "$OUTPUT_DIR"
export OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
PYTHON="${PYTHON:-python3}"
REPRO_ENV="${REPRO_ENV:-$CASE_ROOT/../environment}"
source "$REPRO_ENV/activate.sh"
PYTHON="$REPRO_PYTHON"

export MAX_BONDDIM="${MAX_BONDDIM:-64}"
export DT_FS="${DT_FS:-1}"
export TOTAL_FS="${TOTAL_FS:-200}"
export INITIAL_SITE="${INITIAL_SITE:-0}"
export P3HT_PRIMITIVE_BASIS="${P3HT_PRIMITIVE_BASIS:-singleset_nb18}"
export P3HT_TREE_TOPOLOGY="${P3HT_TREE_TOPOLOGY:-tree}"
export TREE_X_TOPOLOGY="${TREE_X_TOPOLOGY:-singleset_reference}"
export RENO_MS_SHARD_STAGE="${RENO_MS_SHARD_STAGE:-3}"
export RENO_MS_KRYLOV_BLOCK="${RENO_MS_KRYLOV_BLOCK:-64}"
export RENO_MS_EXPANSION_MODE="${RENO_MS_EXPANSION_MODE:-full_graph}"
export RENO_MS_GRAPH_ROUNDS="${RENO_MS_GRAPH_ROUNDS:-0}"
export RENO_MS_GRAPH_HINT_MAXDIM="${RENO_MS_GRAPH_HINT_MAXDIM:-8}"
export RENO_MS_EXPANSION_SEED="${RENO_MS_EXPANSION_SEED:-9012}"
export RENO_MPI_ALLREDUCE_MODE="${RENO_MPI_ALLREDUCE_MODE:-host}"
export STARTUP_SUBSTEPS_N="${STARTUP_SUBSTEPS_N:-1}"
export IF_RDM="${IF_RDM:-1}"
export IF_BOND_ENTROPY="${IF_BOND_ENTROPY:-0}"

mkdir -p "$OUTPUT_DIR"
cd "$OUTPUT_DIR"
# Use Slurm's MPI integration. If needed, export SRUN_MPI_TYPE for your MPI build.
MPI_ARGS=()
if [[ -n "${SRUN_MPI_TYPE:-}" ]]; then MPI_ARGS+=(--mpi="$SRUN_MPI_TYPE"); fi
exec "$PYTHON" "$REPRO_ENV/run_job.py" --script "$CODE_DIR/submit_tree.slurm" -- "$PYTHON" "$REPRO_ENV/mpi_launch.py" -n "${SLURM_NTASKS:-4}" -- "$PYTHON" "$CODE_DIR/rank_gpu.py" "$CODE_DIR/run_dynamics_ttn.py" "$@"

# For the chi=128 trajectory, submit with MAX_BONDDIM=128 DT_FS=0.5.
