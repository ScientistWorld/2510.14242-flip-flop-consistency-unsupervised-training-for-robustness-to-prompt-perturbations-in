#!/bin/bash
# Reference method (gym's F2C settings from scripts/reproduce.sh) rerun with seed 45.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export RT_DIR="$HERE" RT_METHOD_NAME="F2C_seed45"
export RT_TRAIN_ARGS="--seed 45"
bash "$HERE/../lib/run_f2c_variant.sh"
