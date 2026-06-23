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
export F2C_MAX_STEPS="${F2C_MAX_STEPS:-150}"
export F2C_SELECTION_LIMIT="${F2C_SELECTION_LIMIT:-64}"
export F2C_SELECT_EVERY_UPDATES="${F2C_SELECT_EVERY_UPDATES:-4}"

bash scripts/method.sh
python validate.py --compare
