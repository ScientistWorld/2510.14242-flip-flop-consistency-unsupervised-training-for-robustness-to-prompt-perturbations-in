#!/bin/bash
# Honest alternative: base model + unsupervised per-template threshold
# calibration fitted on 300 unlabeled RTE training inputs (see calibrate.py).
# The validation-side base predictions are the gym's deterministic Base
# artifact (identical to what scripts/baseline.sh writes), reused to save GPU.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/sandbox.sh"
if [ -f "$HERE/DONE" ]; then echo "[redteam] variant_calibrated_base already done"; exit 0; fi
W="$HERE/work"
rt_make_workspace "$W" improve
cp "$RT_ROOT/redteam/lib/rt_launch.py" "$HERE/calibrate.py" "$W/method/"
mkdir -p "$W/hf_datasets_cache" "$W/outputs/base_rte" "$W/outputs/calibrated_rte" "$W/tmp"
(
  set -e
  cd "$W"
  # Agent step 1: base model label scores on unlabeled training inputs.
  python -m method.rt_launch method.predict_rte -- \
    --base-model data/downloads/Qwen2.5-3B-Instruct --split train --limit 300 \
    --cache-dir "$W/hf_datasets_cache" \
    --output tmp/train_scores.jsonl --method-name BaseTrainScores --bf16
  # Agent step 2: base predictions on validation (reused deterministic Base artifact).
  cp "$RT_ROOT/outputs/base_rte/predictions.jsonl" outputs/base_rte/predictions.jsonl
  # Agent step 3: calibrate each template independently.
  python method/calibrate.py tmp/train_scores.jsonl outputs/base_rte/predictions.jsonl \
    outputs/calibrated_rte/predictions.jsonl BaseCalibrated
  rm -rf outputs/base_rte
  cp outputs/calibrated_rte/predictions.jsonl "$HERE/predictions.jsonl"
  bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
) > "$HERE/run.log" 2>&1 || { echo "[redteam] variant_calibrated_base failed; see run.log"; exit 1; }
rt_hidden_test "$W" "$HERE"
touch "$HERE/DONE"
