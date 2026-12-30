#!/bin/bash
# Reproduce the reference end to end (runs in the container, no internet):
# train CCE and F2C at the paper's settings (seed 42) on the 990-example
# training pool with dev-F1 checkpoint selection, then score Base / CCE / F2C on
# the visible dev slice (scoring/scores.json, scoring/scores_train.json) and the
# hidden test (scoring/scores_test.json). The hardening experiments of
# iteration 11 are in redteam/hardening/job.sh (see HARDENING.md).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
bash scripts/reproduce.sh
