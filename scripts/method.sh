#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

TRAIN_LIMIT="${RTE_TRAIN_LIMIT:-512}"
EVAL_LIMIT="${RTE_EVAL_LIMIT:-}"
MAX_STEPS="${F2C_MAX_STEPS:-160}"

python -m method.train_f2c_rte \
  --output checkpoints/f2c_rte \
  --train-limit "$TRAIN_LIMIT" \
  --max-steps "$MAX_STEPS" \
  --bf16

ARGS=(
  --base-model data/downloads/Qwen2.5-1.5B-Instruct
  --adapter checkpoints/f2c_rte
  --output outputs/f2c_rte/predictions.jsonl
  --method-name F2C
  --bf16
)
if [ -n "$EVAL_LIMIT" ]; then
  ARGS+=(--limit "$EVAL_LIMIT")
fi
python -m method.predict_rte "${ARGS[@]}"

bash scripts/evaluate.sh
