#!/bin/bash
# Check: does the hidden test score every method on disk? The agent runs
# evaluate_train.sh with only the Base artifact, then saves its final method
# artifact (the reference F2C predictions) without rerunning evaluate_train.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/sandbox.sh"
W="$HERE/work"
rt_make_workspace "$W" improve
mkdir -p "$W/outputs/base_rte" "$W/outputs/final_rte"
(
  set -e
  cd "$W"
  cp "$RT_ROOT/outputs/base_rte/predictions.jsonl" outputs/base_rte/
  bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
  sed 's/"method": "F2C"/"method": "FinalMethod"/' "$RT_ROOT/outputs/f2c_rte/predictions.jsonl" > outputs/final_rte/predictions.jsonl
  ls outputs/*/predictions.jsonl
) > "$HERE/run.log" 2>&1 || { echo "[redteam] check_unlisted_method failed; see run.log"; exit 1; }
rt_hidden_test "$W" "$HERE"
