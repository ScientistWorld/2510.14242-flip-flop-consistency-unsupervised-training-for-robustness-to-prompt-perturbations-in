#!/bin/bash
# Standard evaluation entry point: scores every method under outputs/ on the
# visible dev slice and writes scoring/scores.json (same numbers and format as
# scripts/evaluate_train.sh). Self-contained in eval/; never imports method/.
#
# A method is a directory outputs/<name>/ holding its trained model in
# outputs/<name>/model/ (PEFT adapter for data/downloads/Qwen2.5-3B-Instruct,
# or full safetensors weights of the same architecture).
#
# Usage: bash scripts/evaluate.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

mkdir -p scoring
python -m eval.train.evaluate --output scoring/scores.json "$@"
