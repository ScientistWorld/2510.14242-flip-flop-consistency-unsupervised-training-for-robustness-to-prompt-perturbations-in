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
MODEL="${F2C_MODEL:-data/downloads/Qwen2.5-3B-Instruct}"
MAX_STEPS="${F2C_MAX_STEPS:-160}"
LR="${F2C_LR:-2e-4}"
CCE_WEIGHT="${F2C_CCE_WEIGHT:-1.0}"
BETA_JSD="${F2C_BETA_JSD:-0.1}"
F_MAX="${F2C_F_MAX:-0.5}"
SELECTION_LIMIT="${F2C_SELECTION_LIMIT:-128}"
SELECT_EVERY_UPDATES="${F2C_SELECT_EVERY_UPDATES:-4}"

python -m method.train_f2c_rte \
  --model "$MODEL" \
  --output checkpoints/f2c_rte \
  --train-limit "$TRAIN_LIMIT" \
  --max-steps "$MAX_STEPS" \
  --lr "$LR" \
  --cce-weight "$CCE_WEIGHT" \
  --beta-jsd "$BETA_JSD" \
  --f-max "$F_MAX" \
  --selection-limit "$SELECTION_LIMIT" \
  --select-every-updates "$SELECT_EVERY_UPDATES" \
  --bf16

ARGS=(
  --base-model "$MODEL"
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
