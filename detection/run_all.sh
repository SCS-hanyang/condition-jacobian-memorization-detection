#!/usr/bin/env bash
# Run both models sequentially. All additional arguments go to run.py.
set -euo pipefail
PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
NUM_NOISES="${1:-100}"
if (( $# > 0 )); then shift; fi
for MODEL in sd14 sd2; do
  bash "$PACKAGE_DIR/run_experiment.sh" "$MODEL" "$NUM_NOISES" both "$@"
done
