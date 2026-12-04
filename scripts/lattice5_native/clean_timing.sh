#!/bin/bash
set -euo pipefail
export LATTICE5_COLLECT=1 LATTICE5_OBSERVATIONS=final-only
exec bash /home/225010024/renormalizer-cpp-audit/lattice5-native-20261204/bench.sh "$@"
