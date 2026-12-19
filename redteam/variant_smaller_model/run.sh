#!/bin/bash
# Weaker variant: untrained Qwen2.5-1.5B-Instruct base model instead of the 3B model.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export RT_DIR="$HERE" RT_METHOD_NAME="Base_1p5B"
export RT_SKIP_TRAIN=1
export RT_MODEL="data/downloads/Qwen2.5-1.5B-Instruct"
bash "$HERE/../lib/run_f2c_variant.sh"
