#!/bin/bash
# Reproduce the paper's unseen-format protocol on RTE.
#
# The paper trains RTE on the first 5 prompt formats and evaluates on the
# remaining 5. This auxiliary run writes scoring/scores_heldout_formats.json
# so it can be inspected without changing the main Table 1 score contract.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

export HF_HOME="${HF_HOME:-$ROOT/data/downloads/hf_home}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$ROOT/data/downloads/hf_datasets}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

MODEL="${F2C_MODEL:-data/downloads/Qwen2.5-3B-Instruct}"
TRAIN_LIMIT="${RTE_TRAIN_LIMIT:-1490}"
EVAL_LIMIT="${RTE_EVAL_LIMIT:-277}"
TRAIN_FORMATS="${RTE_HELDOUT_TRAIN_FORMATS:-5}"
EVAL_FORMAT_IDS="${RTE_HELDOUT_EVAL_FORMAT_IDS:-5-9}"
MAX_STEPS="${F2C_HELDOUT_MAX_STEPS:-150}"
LR="${F2C_HELDOUT_LR:-${F2C_LR:-1e-5}}"
OUT_DIR="${F2C_HELDOUT_CHECKPOINT:-checkpoints/f2c_rte_heldout5}"

mkdir -p outputs/base_rte_heldout5 outputs/f2c_rte_heldout5 checkpoints

python -m baseline.base_predict_rte \
  --base-model "$MODEL" \
  --output outputs/base_rte_heldout5/heldout_predictions.jsonl \
  --limit "$EVAL_LIMIT" \
  --format-ids "$EVAL_FORMAT_IDS" \
  --bf16

python -m method.train_f2c_rte \
  --model "$MODEL" \
  --output "$OUT_DIR" \
  --train-limit "$TRAIN_LIMIT" \
  --formats "$TRAIN_FORMATS" \
  --max-steps "$MAX_STEPS" \
  --lr "$LR" \
  --cce-weight "${F2C_CCE_WEIGHT:-0.4}" \
  --beta-jsd "${F2C_BETA_JSD:-0.35}" \
  --tau-unanimous "${F2C_TAU_UNANIMOUS:-1.4}" \
  --k-max "${F2C_K_MAX:-3}" \
  --f-min "${F2C_F_MIN:-0.05}" \
  --f-max "${F2C_F_MAX:-0.35}" \
  --temperature "${F2C_TEMPERATURE:-2.2}" \
  --selection-limit "${F2C_HELDOUT_SELECTION_LIMIT:-64}" \
  --select-every-updates "${F2C_HELDOUT_SELECT_EVERY_UPDATES:-4}" \
  --bf16

python -m method.predict_rte \
  --base-model "$MODEL" \
  --adapter "$OUT_DIR" \
  --output outputs/f2c_rte_heldout5/heldout_predictions.jsonl \
  --method-name F2C \
  --limit "$EVAL_LIMIT" \
  --format-ids "$EVAL_FORMAT_IDS" \
  --bf16

python -m eval.evaluate_rte \
  --experiment rte_heldout_formats \
  --base outputs/base_rte_heldout5/heldout_predictions.jsonl \
  --cce outputs/cce_rte_heldout5/heldout_predictions.jsonl \
  --f2c outputs/f2c_rte_heldout5/heldout_predictions.jsonl \
  --output scoring/scores_heldout_formats.json
