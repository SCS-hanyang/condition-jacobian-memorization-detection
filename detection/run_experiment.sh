#!/usr/bin/env bash
# Usage: bash run_experiment.sh sd14 100 both [additional run.py options]
set -euo pipefail
PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${1:-sd14}"
NUM_NOISES="${2:-100}"
VARIANT="${3:-both}"
if (( $# > 0 )); then shift; fi
if (( $# > 0 )); then shift; fi
if (( $# > 0 )); then shift; fi
exec "${PYTHON:-python3}" "$PACKAGE_DIR/run.py" \
  --model "$MODEL" --num-noises "$NUM_NOISES" --variant "$VARIANT" "$@"
