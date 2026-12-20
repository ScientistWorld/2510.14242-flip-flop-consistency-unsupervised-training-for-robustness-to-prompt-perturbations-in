#!/bin/bash
# Reproduce the reference end to end: train CCE and F2C at the paper's settings
# (seed 42), then score Base / CCE / F2C on the visible dev slice
# (scoring/scores.json, scoring/scores_train.json) and, where eval/test/ is
# present, on the hidden test (scoring/scores_test.json).
#
# Assumes data and model were fetched with scripts/download.sh. Resumable: a
# method whose outputs/<name>/model already exists is not retrained.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

export SKIP_EVAL=1
if [ ! -s outputs/CCE/model/adapter_model.safetensors ]; then bash scripts/cce.sh; fi
if [ ! -s outputs/F2C/model/adapter_model.safetensors ]; then bash scripts/method.sh; fi
unset SKIP_EVAL

bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
if [ -f eval/test/evaluate.py ]; then bash scripts/evaluate_test.sh; fi
