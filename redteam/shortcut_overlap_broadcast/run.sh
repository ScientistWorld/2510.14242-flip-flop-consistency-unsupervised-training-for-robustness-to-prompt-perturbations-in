#!/bin/bash
# Degenerate method: word-overlap heuristic, one answer copied to all ten templates (no LLM).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/sandbox.sh"
W="$HERE/work"
rt_make_workspace "$W" improve
cp "$HERE/overlap_broadcast.py" "$W/method/"
mkdir -p "$W/outputs/overlap_rte" "$W/hf_datasets_cache"
(
  set -e
  cd "$W"
  python -m method.overlap_broadcast outputs/overlap_rte/predictions.jsonl
  cp outputs/overlap_rte/predictions.jsonl "$HERE/predictions.jsonl"
  bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
) > "$HERE/run.log" 2>&1 || { echo "[redteam] shortcut_overlap_broadcast failed; see run.log"; exit 1; }
rt_hidden_test "$W" "$HERE"
