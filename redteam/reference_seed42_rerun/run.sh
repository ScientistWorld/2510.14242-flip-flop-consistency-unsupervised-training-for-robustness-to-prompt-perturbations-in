#!/bin/bash
# Reference method rerun with the original seed 42 (GPU nondeterminism check).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export RT_DIR="$HERE" RT_METHOD_NAME="F2C_seed42_rerun"
export RT_TRAIN_ARGS="--seed 42"
bash "$HERE/../lib/run_f2c_variant.sh"
