#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

LIMIT="${RTE_EVAL_LIMIT:-}"
MODEL="${F2C_MODEL:-data/downloads/Qwen2.5-3B-Instruct}"
ARGS=(--base-model "$MODEL" --output outputs/base_rte/predictions.jsonl --bf16)
if [ -n "$LIMIT" ]; then
  ARGS+=(--limit "$LIMIT")
fi

python -m baseline.base_predict_rte "${ARGS[@]}"
bash scripts/evaluate.sh
