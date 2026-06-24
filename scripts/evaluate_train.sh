#!/bin/bash
# Visible train-slice evaluator for the RTE prompt-robustness gym.
#
# Mirrors scripts/evaluate.sh's artifact-scoring contract: it reads existing
# prediction JSONL files, does not import method/, and writes a scoring JSON.
# With no explicit paths, it enumerates all outputs/*_rte/predictions.jsonl
# and outputs/*/predictions.jsonl artifacts found on disk.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

mkdir -p scoring

python -m eval.train.evaluate "$@"
