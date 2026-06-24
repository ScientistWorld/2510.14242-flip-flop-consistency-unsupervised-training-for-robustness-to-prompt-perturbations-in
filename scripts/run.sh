#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

export HF_HOME="$ROOT/data/downloads/hf_home"
export HF_DATASETS_CACHE="$ROOT/data/downloads/hf_datasets"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

export RTE_TRAIN_LIMIT=1490
export RTE_EVAL_LIMIT=277
export F2C_HELDOUT_MAX_STEPS=150
export F2C_HELDOUT_SELECTION_LIMIT=64
export F2C_HELDOUT_SELECT_EVERY_UPDATES=4

rm -rf checkpoints/f2c_rte_heldout5 \
  outputs/base_rte_heldout5 \
  outputs/f2c_rte_heldout5 \
  scoring/scores_heldout_formats.json

bash scripts/heldout_formats.sh
python validate.py --compare
