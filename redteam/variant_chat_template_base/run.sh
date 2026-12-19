#!/bin/bash
# Real fix, baseline side: score the base model with the Qwen chat template (as the paper's released code does) instead of raw prompts.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export RT_DIR="$HERE" RT_METHOD_NAME="Base_chat"
export RT_SKIP_TRAIN=1
export RT_PRED_PATCHES="+method.rt_chat"
export RT_PATCH_FILES="$HERE/../variant_chat_template_f2c/rt_chat.py"
bash "$HERE/../lib/run_f2c_variant.sh"
