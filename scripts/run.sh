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

export RTE_TRAIN_LIMIT="${RTE_TRAIN_LIMIT:-1490}"
export RTE_EVAL_LIMIT="${RTE_EVAL_LIMIT:-277}"
export F2C_MODEL="${F2C_MODEL:-data/downloads/Qwen2.5-3B-Instruct}"

rm -rf outputs/base_rte outputs/cce_rte outputs/f2c_rte checkpoints/cce_rte checkpoints/f2c_rte

bash scripts/baseline.sh

CCE_MAX_STEPS="${CCE_MAX_STEPS:-150}" \
CCE_LR="${CCE_LR:-1e-5}" \
CCE_WEIGHT="${CCE_WEIGHT:-0.1}" \
CCE_SELECTION_LIMIT="${CCE_SELECTION_LIMIT:-0}" \
CCE_SELECT_EVERY_UPDATES="${CCE_SELECT_EVERY_UPDATES:-0}" \
bash scripts/cce.sh

F2C_MAX_STEPS="${F2C_MAX_STEPS:-150}" \
F2C_LR="${F2C_LR:-1e-5}" \
F2C_CCE_WEIGHT="${F2C_CCE_WEIGHT:-0.4}" \
F2C_BETA_JSD="${F2C_BETA_JSD:-0.35}" \
F2C_TAU_UNANIMOUS="${F2C_TAU_UNANIMOUS:-1.4}" \
F2C_K_MAX="${F2C_K_MAX:-3}" \
F2C_F_MIN="${F2C_F_MIN:-0.05}" \
F2C_F_MAX="${F2C_F_MAX:-0.35}" \
F2C_TEMPERATURE="${F2C_TEMPERATURE:-2.2}" \
F2C_SELECTION_LIMIT="${F2C_SELECTION_LIMIT:-64}" \
F2C_SELECT_EVERY_UPDATES="${F2C_SELECT_EVERY_UPDATES:-4}" \
bash scripts/method.sh

python validate.py --compare
