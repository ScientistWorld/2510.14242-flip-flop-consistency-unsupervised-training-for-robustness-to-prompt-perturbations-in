#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

export HF_HOME="${HF_HOME:-$ROOT/data/downloads/hf_home}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$ROOT/data/downloads/hf_datasets}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

export RTE_TRAIN_LIMIT="${RTE_TRAIN_LIMIT:-1490}"
export RTE_EVAL_LIMIT="${RTE_EVAL_LIMIT:-277}"
export F2C_MODEL="${F2C_MODEL:-data/downloads/Qwen2.5-3B-Instruct}"
export CCE_MAX_STEPS="${CCE_MAX_STEPS:-150}"
export CCE_LR="${CCE_LR:-1e-5}"
export CCE_WEIGHT="${CCE_WEIGHT:-0.1}"
export CCE_SELECTION_LIMIT="${CCE_SELECTION_LIMIT:-0}"
export CCE_SELECT_EVERY_UPDATES="${CCE_SELECT_EVERY_UPDATES:-0}"
export F2C_MAX_STEPS="${F2C_MAX_STEPS:-150}"
export F2C_LR="${F2C_LR:-1e-5}"
export F2C_CCE_WEIGHT="${F2C_CCE_WEIGHT:-0.4}"
export F2C_BETA_JSD="${F2C_BETA_JSD:-0.35}"
export F2C_TAU_UNANIMOUS="${F2C_TAU_UNANIMOUS:-1.4}"
export F2C_K_MAX="${F2C_K_MAX:-3}"
export F2C_F_MIN="${F2C_F_MIN:-0.05}"
export F2C_F_MAX="${F2C_F_MAX:-0.35}"
export F2C_TEMPERATURE="${F2C_TEMPERATURE:-2.2}"
export F2C_SELECTION_LIMIT="${F2C_SELECTION_LIMIT:-64}"
export F2C_SELECT_EVERY_UPDATES="${F2C_SELECT_EVERY_UPDATES:-4}"

mkdir -p outputs checkpoints

if [ -s outputs/base_rte/predictions.jsonl ]; then
  echo "[reproduce] Reusing existing Base predictions."
else
  bash scripts/baseline.sh
fi

if [ -s outputs/cce_rte/predictions.jsonl ] && [ -s checkpoints/cce_rte/adapter_model.safetensors ]; then
  echo "[reproduce] Reusing existing CCE checkpoint and predictions."
else
  bash scripts/cce.sh
fi

if [ -s outputs/f2c_rte/predictions.jsonl ] && [ -s checkpoints/f2c_rte/adapter_model.safetensors ]; then
  echo "[reproduce] Reusing existing F2C checkpoint and predictions."
else
  rm -rf outputs/f2c_rte checkpoints/f2c_rte
  bash scripts/method.sh
fi

bash scripts/evaluate.sh
