#!/bin/bash
# Real fix: reference F2C training and prediction with the Qwen chat template, as the paper's released code does.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export RT_DIR="$HERE" RT_METHOD_NAME="F2C_chat"
export RT_TRAIN_PATCHES="+method.rt_chat"
export RT_PRED_PATCHES="+method.rt_chat"
export RT_PATCH_FILES="$HERE/rt_chat.py"
bash "$HERE/../lib/run_f2c_variant.sh"
