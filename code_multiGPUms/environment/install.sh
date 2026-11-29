#!/usr/bin/env bash
# Usage: bash code_multiGPUms/environment/install.sh [--cpu] [--prefix PATH]
# Default: Linux x86-64, CUDA 12.4, a matched OpenMPI/mpi4py pair, pinned core,
# and the archived SPADE runtime. No modules, sudo, or shell startup edits.
set -euo pipefail
ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="$ENV_DIR/.runtime"
GPU=1
while (( $# )); do
    case "$1" in
        --cpu) GPU=0; shift ;;
        --prefix) PREFIX="${2:?Missing prefix}"; shift 2 ;;
        --help|-h) sed -n '2,4p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
[[ "$(uname -s)/$(uname -m)" == Linux/x86_64 ]] || {
    echo 'This archived runtime targets Linux x86-64.' >&2; exit 2;
}
mkdir -p "$ENV_DIR/.cache"
(cd "$ENV_DIR/vendor" && sha256sum --check SHA256SUMS)
tar -xjf "$ENV_DIR/vendor/micromamba-linux-64.tar.bz2" -C "$ENV_DIR/.cache" bin/micromamba
export MAMBA_ROOT_PREFIX="$ENV_DIR/.cache/mamba"
MAMBA="$ENV_DIR/.cache/bin/micromamba"
LOCK="$ENV_DIR/conda-linux-64-cpu.lock"
if (( GPU )); then LOCK="$ENV_DIR/conda-linux-64-cuda12.lock"; fi
if [[ -f "$PREFIX/conda-meta/history" ]]; then
    echo 'The prefix already exists. Use a new --prefix to install a different profile.' >&2
    exit 2
fi
"$MAMBA" create -y -p "$PREFIX" -f "$LOCK"
"$PREFIX/bin/python" -m pip install --no-index --no-deps "$ENV_DIR/vendor/print_tree2-0.9.10-py3-none-any.whl"
mkdir -p "$ENV_DIR/.cache/core"
tar -xzf "$ENV_DIR/vendor/renormalizer-54265fe.tar.gz" -C "$ENV_DIR/.cache/core"
"$PREFIX/bin/python" -m pip install --no-deps --no-build-isolation "$ENV_DIR/.cache/core/renormalizer-source"
mkdir -p "$PREFIX/spade"
cat "$ENV_DIR"/vendor/spade-linux-x86_64.tar.gz.part[0-9][0-9] | tar -xzf - -C "$PREFIX/spade"
printf '%s\n' "$(cd "$PREFIX" && pwd)" > "$ENV_DIR/prefix"
export REPRO_PREFIX="$(cd "$PREFIX" && pwd)"
source "$ENV_DIR/activate.sh"
CHECK_ARGS=()
if (( GPU )); then CHECK_ARGS+=(--cuda-libraries); fi
"$REPRO_PYTHON" "$ENV_DIR/doctor.py" "${CHECK_ARGS[@]}"
printf '\nInstalled. Activate with: source %q/activate.sh\n' "$ENV_DIR"
