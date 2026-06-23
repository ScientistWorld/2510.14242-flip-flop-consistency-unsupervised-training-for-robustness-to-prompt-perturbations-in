#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

export HF_HOME=/home/user/data/downloads/hf_home
export HF_DATASETS_CACHE=/home/user/data/downloads/hf_datasets
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

RTE_TRAIN_LIMIT="${RTE_TRAIN_LIMIT:-1490}" \
RTE_EVAL_LIMIT="${RTE_EVAL_LIMIT:-277}" \
F2C_MODEL="${F2C_MODEL:-data/downloads/Qwen2.5-3B-Instruct}" \
F2C_MAX_STEPS="${F2C_MAX_STEPS:-96}" \
F2C_LR="${F2C_LR:-2e-5}" \
F2C_CCE_WEIGHT="${F2C_CCE_WEIGHT:-0.5}" \
F2C_BETA_JSD="${F2C_BETA_JSD:-0.05}" \
F2C_F_MAX="${F2C_F_MAX:-0.2}" \
F2C_SELECTION_LIMIT="${F2C_SELECTION_LIMIT:-0}" \
F2C_SELECT_EVERY_UPDATES="${F2C_SELECT_EVERY_UPDATES:-2}" \
bash scripts/reproduce.sh

python validate.py --compare
