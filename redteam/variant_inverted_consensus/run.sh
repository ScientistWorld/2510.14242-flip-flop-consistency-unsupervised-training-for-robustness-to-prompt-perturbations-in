#!/bin/bash
# Weaker variant (key idea broken): pseudo-label is the MINORITY vote instead of the strict-majority consensus, CCE only, no checkpoint selection, so the trained adapter is what gets scored.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export RT_DIR="$HERE" RT_METHOD_NAME="F2C_inverted"
export RT_TRAIN_ARGS="--selection-limit 0 --select-every-updates 0"
export RT_TRAIN_PATCHES="+method.rt_inverted_consensus"
export RT_PATCH_FILES="$HERE/rt_inverted_consensus.py"
bash "$HERE/../lib/run_f2c_variant.sh"
