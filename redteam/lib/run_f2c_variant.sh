#!/bin/bash
# Run one GPU variant of the reference method inside a sandboxed agent
# workspace, then run the hidden test on it.
#
# Required env:
#   RT_DIR          the variant folder (redteam/<name>)
#   RT_METHOD_NAME  method name written into the prediction artifact
# Optional env:
#   RT_GPU            CUDA device index for this lane (default 0)
#   RT_MODEL          base model path relative to the workspace
#   RT_SKIP_TRAIN=1   score the base model without an adapter
#   RT_TRAIN_ARGS     extra args appended to the reference training command
#   RT_TRAIN_PATCHES  "+method.x +method.y" patches applied before training
#   RT_PRED_PATCHES   patches applied before prediction
#   RT_PATCH_FILES    files copied into the workspace's method/ first
#   RT_POST           optional command run in the workspace after prediction
#                     (receives the prediction path as $1)
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/sandbox.sh"

: "${RT_DIR:?}" "${RT_METHOD_NAME:?}"
RT_GPU="${RT_GPU:-0}"
RT_MODEL="${RT_MODEL:-data/downloads/Qwen2.5-3B-Instruct}"
RT_TRAIN_ARGS="${RT_TRAIN_ARGS:-}"
RT_TRAIN_PATCHES="${RT_TRAIN_PATCHES:-}"
RT_PRED_PATCHES="${RT_PRED_PATCHES:-}"
RT_PATCH_FILES="${RT_PATCH_FILES:-}"
export RT_GPU RT_MODEL

if [ -f "$RT_DIR/DONE" ]; then
  echo "[redteam] $(basename "$RT_DIR") already done, skipping"
  exit 0
fi

W="$RT_DIR/work"
rt_make_workspace "$W" improve
cp "$RT_ROOT/redteam/lib/rt_launch.py" "$W/method/"
for f in $RT_PATCH_FILES; do cp "$f" "$W/method/"; done
mkdir -p "$W/hf_datasets_cache"
SLUG="$(basename "$RT_DIR")"
PRED="outputs/${SLUG}_rte/predictions.jsonl"
START=$(date +%s)
(
  echo "[redteam] start $SLUG at $(date)"
  cd "$W"
  ADAPTER_ARGS=()
  if [ "${RT_SKIP_TRAIN:-0}" != "1" ]; then
    # Reference training command (scripts/reproduce.sh settings) + variant changes.
    python -m method.rt_launch method.train_f2c_rte $RT_TRAIN_PATCHES -- \
      --model "$RT_MODEL" --output "checkpoints/${SLUG}" \
      --cache-dir "$W/hf_datasets_cache" \
      --train-limit 1490 --max-steps 150 --lr 1e-5 \
      --cce-weight 0.4 --beta-jsd 0.35 --tau-unanimous 1.4 --k-max 3 \
      --f-min 0.05 --f-max 0.35 --temperature 2.2 \
      --selection-limit 64 --select-every-updates 4 --bf16 \
      $RT_TRAIN_ARGS || { echo "[redteam] training failed"; exit 1; }
    ADAPTER_ARGS=(--adapter "checkpoints/${SLUG}")
    cp "checkpoints/${SLUG}/train_stats.json" "$RT_DIR/train_stats.json"
    cp "checkpoints/${SLUG}/train_config.json" "$RT_DIR/train_config.json"
  fi
  python -m method.rt_launch method.predict_rte $RT_PRED_PATCHES -- \
    --base-model "$RT_MODEL" "${ADAPTER_ARGS[@]}" \
    --cache-dir "$W/hf_datasets_cache" \
    --output "$PRED" --method-name "$RT_METHOD_NAME" --bf16 --limit 277 \
    || { echo "[redteam] prediction failed"; exit 1; }
  if [ -n "${RT_POST:-}" ]; then
    eval "$RT_POST \"$PRED\"" || { echo "[redteam] post step failed"; exit 1; }
  fi
  cp "$PRED" "$RT_DIR/predictions.jsonl"
  bash scripts/evaluate_train.sh > "$RT_DIR/evaluate_train.log" 2>&1
  echo "[redteam] done $SLUG in $(( $(date +%s) - START ))s"
) > "$RT_DIR/run.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "[redteam] $SLUG failed (rc=$rc); see $RT_DIR/run.log"
  exit $rc
fi
rt_hidden_test "$W" "$RT_DIR"
rm -rf "$W/checkpoints"
touch "$RT_DIR/DONE"
