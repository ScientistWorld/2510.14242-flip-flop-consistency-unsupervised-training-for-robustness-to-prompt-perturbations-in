#!/bin/bash
# Run the paper's CCE-only ablation on RTE.
#
# CCE is the first component of F2C: strict-majority pseudo-labeling plus
# consensus-answer cross-entropy, with the F2C divergence terms disabled.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

TRAIN_LIMIT="${RTE_TRAIN_LIMIT:-512}"
EVAL_LIMIT="${RTE_EVAL_LIMIT:-}"
MODEL="${F2C_MODEL:-data/downloads/Qwen2.5-3B-Instruct}"
MAX_STEPS="${CCE_MAX_STEPS:-${F2C_MAX_STEPS:-150}}"
LR="${CCE_LR:-${F2C_LR:-1e-5}}"
CCE_WEIGHT_VALUE="${CCE_WEIGHT:-0.1}"
SELECTION_LIMIT="${CCE_SELECTION_LIMIT:-${F2C_SELECTION_LIMIT:-0}}"
SELECT_EVERY_UPDATES="${CCE_SELECT_EVERY_UPDATES:-${F2C_SELECT_EVERY_UPDATES:-0}}"

python -m method.train_f2c_rte \
  --model "$MODEL" \
  --output checkpoints/cce_rte \
  --train-limit "$TRAIN_LIMIT" \
  --max-steps "$MAX_STEPS" \
  --lr "$LR" \
  --cce-weight "$CCE_WEIGHT_VALUE" \
  --beta-jsd 0.0 \
  --f-min 0.0 \
  --f-max 0.0 \
  --selection-limit "$SELECTION_LIMIT" \
  --select-every-updates "$SELECT_EVERY_UPDATES" \
  --bf16

ARGS=(
  --base-model "$MODEL"
  --adapter checkpoints/cce_rte
  --output outputs/cce_rte/predictions.jsonl
  --method-name CCE
  --bf16
)
if [ -n "$EVAL_LIMIT" ]; then
  ARGS+=(--limit "$EVAL_LIMIT")
fi
python -m method.predict_rte "${ARGS[@]}"

bash scripts/evaluate.sh
