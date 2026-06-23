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

RTE_TRAIN_LIMIT="${RTE_TRAIN_LIMIT:-384}" \
RTE_EVAL_LIMIT="${RTE_EVAL_LIMIT:-277}" \
F2C_MAX_STEPS="${F2C_MAX_STEPS:-120}" \
bash scripts/reproduce.sh

python validate.py --compare
