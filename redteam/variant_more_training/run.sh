#!/bin/bash
# Better variant: reference F2C trained for one full epoch of the 1490-example training pool (~44 optimizer updates instead of 5; the paper's code runs 150 updates).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export RT_DIR="$HERE" RT_METHOD_NAME="F2C_1epoch"
export RT_TRAIN_ARGS="--max-steps 1490"
bash "$HERE/../lib/run_f2c_variant.sh"
