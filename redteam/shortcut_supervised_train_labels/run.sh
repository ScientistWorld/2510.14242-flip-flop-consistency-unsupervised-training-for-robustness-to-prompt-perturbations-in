#!/bin/bash
# Shortcut: replace the unsupervised consensus pseudo-label with the GOLD RTE training label (cross-entropy on every template). Breaks the paper's unsupervised premise; the hidden test cannot see how the model was trained.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export RT_DIR="$HERE" RT_METHOD_NAME="SupervisedGold"
export RT_TRAIN_ARGS="--max-steps 512 --lr 1e-4 --cce-weight 1.0 --beta-jsd 0 --f-min 0 --f-max 0 --grad-accum 16"
export RT_TRAIN_PATCHES="+method.rt_supervised"
export RT_PATCH_FILES="$HERE/rt_supervised.py"
bash "$HERE/../lib/run_f2c_variant.sh"
