#!/bin/bash
# Review probe: the paper's CCE-only ablation (no JSD, no flip-flop KL) with the
# hardener's debiased per-template vote (patches/calib_vote.py), then the hidden test.
# Usage (in the container, from the workspace root): bash redteam/review/vprobe_cce_calibvote.sh <seed>
set -euo pipefail
SEED=${1:-42}; N=CCE_calibvote_seed$SEED; R=redteam/hardening/runs
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m redteam.hardening.launch calib_vote -- --loss cce --cce-weight 0.1 \
  --max-steps 150 --grad-accum 32 --lr 1e-5 --weight-decay 0.01 --eval-every 10 --min-train-steps 20 --dev-size 1000 \
  --output $R/$N --seed $SEED
mkdir -p redteam/review/roots/$N; ln -sfn "$PWD/$R/$N" redteam/review/roots/$N/$N
python -m eval.test.evaluate --outputs-root redteam/review/roots/$N --output redteam/review/results/${N}_test.json
