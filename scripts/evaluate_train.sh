#!/bin/bash
# Visible dev-slice evaluator for the RTE prompt-robustness gym. Run with no arguments.
#
# Same interface and scoring as the hidden test: every subdirectory
# outputs/<name>/ is a method whose trained model lives in outputs/<name>/model/;
# the evaluator runs it (and the untrained base model as "Base") on 277 labeled
# derived-validation examples from the official RTE train split and writes
# scoring/scores_train.json. Needs a GPU for practical speed.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

mkdir -p scoring
python -m eval.train.evaluate "$@"
