#!/bin/bash
# GPU lane B (RT_GPU=1): remaining seed, weaker/better variants, supervised shortcut.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export RT_GPU="${RT_GPU:-1}"
for d in reference_seed45 variant_less_training variant_chat_template_base variant_calibrated_base \
         variant_inverted_consensus variant_chat_template_f2c variant_smaller_model \
         shortcut_supervised_train_labels reference_seed42_rerun; do
  echo "== $d $(date)"; bash "$HERE/$d/run.sh" || echo "[redteam] $d returned non-zero"
done
