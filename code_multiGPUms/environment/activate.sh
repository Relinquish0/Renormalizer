#!/usr/bin/env bash
# Source this file; it can also use an existing Python environment.
REPRO_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPRO_ENV
if [[ -z "${REPRO_PREFIX:-}" && -f "$REPRO_ENV/prefix" ]]; then
    IFS= read -r REPRO_PREFIX < "$REPRO_ENV/prefix"
fi
REPRO_PREFIX="${REPRO_PREFIX:-$REPRO_ENV/.runtime}"
export REPRO_PREFIX
if [[ -x "$REPRO_PREFIX/bin/python" ]]; then
    export PATH="$REPRO_PREFIX/bin:$PATH"
    export REPRO_PYTHON="$REPRO_PREFIX/bin/python"
    export CONDA_PREFIX="$REPRO_PREFIX"
    if [[ -x "$REPRO_PREFIX/bin/mpirun" ]]; then
        export OPAL_PREFIX="$REPRO_PREFIX" MPI_ROOT="$REPRO_PREFIX" MPI_HOME="$REPRO_PREFIX"
    fi
else
    export REPRO_PYTHON="${PYTHON:-python3}"
fi
if [[ -d "$REPRO_PREFIX/lib" ]]; then
    export LD_LIBRARY_PATH="$REPRO_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if [[ -d "$REPRO_PREFIX/spade/lib" ]]; then
    export LD_LIBRARY_PATH="$REPRO_PREFIX/spade/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if [[ -x "$REPRO_PREFIX/spade/bin/spade" ]]; then
    export SPADE_BINARY="${SPADE_BINARY:-$REPRO_PREFIX/spade/bin/spade}"
fi
export PYTHONDONTWRITEBYTECODE=1
