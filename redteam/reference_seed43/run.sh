#!/bin/bash
# Reference method (gym's F2C settings from scripts/reproduce.sh) rerun with seed 43.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export RT_DIR="$HERE" RT_METHOD_NAME="F2C_seed43"
export RT_TRAIN_ARGS="--seed 43"
bash "$HERE/../lib/run_f2c_variant.sh"
