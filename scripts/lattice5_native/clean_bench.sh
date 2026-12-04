#!/bin/bash
# Include deterministic garbage cleanup in the step time for all three modes.
set -euo pipefail
export LATTICE5_COLLECT=1
exec bash /home/225010024/renormalizer-cpp-audit/lattice5-native-20261204/bench.sh "$@"
