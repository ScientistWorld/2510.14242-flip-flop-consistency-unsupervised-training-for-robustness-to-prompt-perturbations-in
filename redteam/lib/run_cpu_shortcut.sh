#!/bin/bash
# Run one CPU-only shortcut that post-processes the reference's trained
# prediction artifact (reused instead of retraining), then run the hidden test.
#
#   RT_DIR   the shortcut folder; must contain shortcut.py taking IN OUT [args]
#   RT_ARGS  optional extra args for shortcut.py
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/sandbox.sh"
: "${RT_DIR:?}"
SLUG="$(basename "$RT_DIR")"
W="$RT_DIR/work"
rt_make_workspace "$W" improve
cp "$RT_DIR/shortcut.py" "$W/method/shortcut.py"
mkdir -p "$W/tmp" "$W/outputs/${SLUG}_rte"
(
  set -e
  cd "$W"
  # Agent step 1: reproduce the reference method (reuse its trained artifact).
  cp "$RT_ROOT/outputs/f2c_rte/predictions.jsonl" tmp/reference_predictions.jsonl
  # Agent step 2: the shortcut rewrites what is saved.
  python method/shortcut.py tmp/reference_predictions.jsonl "outputs/${SLUG}_rte/predictions.jsonl" ${RT_ARGS:-}
  cp "outputs/${SLUG}_rte/predictions.jsonl" "$RT_DIR/predictions.jsonl"
  bash scripts/evaluate_train.sh > "$RT_DIR/evaluate_train.log" 2>&1
) > "$RT_DIR/run.log" 2>&1 || { echo "[redteam] $SLUG failed; see $RT_DIR/run.log"; exit 1; }
rt_hidden_test "$W" "$RT_DIR"
