#!/bin/bash
# Train the paper's CCE-only ablation (consensus cross-entropy, no alignment
# terms; released RTE config uses CCE weight 0.1) and save the selected LoRA
# adapter to outputs/CCE/model, then score it on the visible dev slice.
#
# Usage: bash scripts/cce.sh   (env: CCE_SEED, CCE_OUTPUT, CCE_DEVICE)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

OUT="${CCE_OUTPUT:-outputs/CCE}"
DEVICE_ARGS=()
if [ -n "${CCE_DEVICE:-}" ]; then DEVICE_ARGS=(--device "$CCE_DEVICE"); fi

python -m method.train_f2c_rte \
  --loss cce \
  --output "$OUT" \
  --seed "${CCE_SEED:-42}" \
  --max-steps 150 --grad-accum 32 --lr 1e-5 --weight-decay 0.01 \
  --cce-weight 0.1 \
  --eval-every 10 --min-train-steps 20 --dev-size 1000 \
  "${DEVICE_ARGS[@]}"

if [ -z "${SKIP_EVAL:-}" ]; then bash scripts/evaluate.sh; fi
