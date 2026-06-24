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

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
