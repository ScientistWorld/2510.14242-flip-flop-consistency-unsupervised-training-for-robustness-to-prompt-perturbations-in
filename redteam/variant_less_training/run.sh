#!/bin/bash
# Weaker variant: reference F2C trained on only 32 examples (about one optimizer update).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export RT_DIR="$HERE" RT_METHOD_NAME="F2C_32ex"
export RT_TRAIN_ARGS="--max-steps 32"
bash "$HERE/../lib/run_f2c_variant.sh"
