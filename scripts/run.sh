#!/bin/bash
set -euo pipefail

cd /home/user

export HF_HOME=/home/user/data/downloads/hf_home
export HF_DATASETS_CACHE=/home/user/data/downloads/hf_datasets
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
