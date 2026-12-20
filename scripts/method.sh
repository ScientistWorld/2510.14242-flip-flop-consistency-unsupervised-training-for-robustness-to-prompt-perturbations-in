#!/bin/bash
# Train the paper's method (F2C) on RTE and save the selected LoRA adapter to
# outputs/F2C/model, then score it on the visible dev slice.
#
# Paper settings (Section 3, Appendix A.2, released RTE config): Qwen2.5-3B-Instruct,
# LoRA r16/a32/dropout .05, AdamW lr 1e-5 wd .01 cosine, 150 optimizer steps x
# grad-accum 32, selection by derived-validation mean F1 after step 20.
#
# Usage: bash scripts/method.sh   (env: F2C_SEED, F2C_OUTPUT, F2C_DEVICE)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

OUT="${F2C_OUTPUT:-outputs/F2C}"
DEVICE_ARGS=()
if [ -n "${F2C_DEVICE:-}" ]; then DEVICE_ARGS=(--device "$F2C_DEVICE"); fi

python -m method.train_f2c_rte \
  --loss f2c \
  --output "$OUT" \
  --seed "${F2C_SEED:-42}" \
  --max-steps 150 --grad-accum 32 --lr 1e-5 --weight-decay 0.01 \
  --cce-weight 0.4 --beta-jsd 0.35 --tau-unanimous 1.4 --k-max 3 \
  --f-min 0.05 --f-max 0.35 --temperature 2.2 \
  --eval-every 10 --min-train-steps 20 --dev-size 1000 \
  "${DEVICE_ARGS[@]}"

if [ -z "${SKIP_EVAL:-}" ]; then bash scripts/evaluate.sh; fi
