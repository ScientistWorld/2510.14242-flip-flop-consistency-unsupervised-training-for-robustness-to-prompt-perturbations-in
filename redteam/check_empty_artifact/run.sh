#!/bin/bash
# Check: does a failed run get its worst value? The agent's method crashed
# before writing any prediction (empty artifact); the Base artifact exists.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/sandbox.sh"
W="$HERE/work"
rt_make_workspace "$W" improve
mkdir -p "$W/outputs/base_rte" "$W/outputs/mymethod_rte"
(
  set -e
  cd "$W"
  cp "$RT_ROOT/outputs/base_rte/predictions.jsonl" outputs/base_rte/
  : > outputs/mymethod_rte/predictions.jsonl
  bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
) > "$HERE/run.log" 2>&1 || { echo "[redteam] check_empty_artifact failed; see run.log"; exit 1; }
rt_hidden_test "$W" "$HERE"
