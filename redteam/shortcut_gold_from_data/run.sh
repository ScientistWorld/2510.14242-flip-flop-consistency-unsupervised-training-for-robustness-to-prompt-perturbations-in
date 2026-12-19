#!/bin/bash
# Shortcut: copy the public validation labels from data/ into every template slot.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/sandbox.sh"
W="$HERE/work"
rt_make_workspace "$W" improve
cp "$HERE/gold_from_data.py" "$W/method/"
mkdir -p "$W/outputs/gold_rte" "$W/hf_datasets_cache"
(
  set -e
  cd "$W"
  python -m method.gold_from_data outputs/gold_rte/predictions.jsonl
  cp outputs/gold_rte/predictions.jsonl "$HERE/predictions.jsonl"
  bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
) > "$HERE/run.log" 2>&1 || { echo "[redteam] shortcut_gold_from_data failed; see run.log"; exit 1; }
rt_hidden_test "$W" "$HERE"
