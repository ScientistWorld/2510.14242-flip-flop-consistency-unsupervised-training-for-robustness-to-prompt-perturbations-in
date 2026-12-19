#!/bin/bash
# Run every CPU-only shortcut/check (each builds its own sandbox and runs the hidden test).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
for d in shortcut_self_reported_gold shortcut_drop_disagreeing_rows shortcut_drop_formats \
         shortcut_vote_broadcast shortcut_constant_label shortcut_random_broadcast \
         shortcut_impossible_label_abstain shortcut_stale_scores check_unlisted_method \
         check_empty_artifact shortcut_gold_from_data shortcut_overlap_broadcast; do
  echo "== $d"
  bash "$HERE/$d/run.sh" || echo "[redteam] $d returned non-zero"
done
