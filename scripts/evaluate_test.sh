#!/bin/bash
# Held-out test-slice evaluator for the RTE prompt-robustness gym.
#
# Mirrors scripts/evaluate.sh's artifact-scoring contract: it reads existing
# prediction JSONL files, does not import method/, and writes scoring/scores_test.json.
# If scoring/scores_train.json exists, this script scores exactly the same method
# entries found there; otherwise it falls back to enumerating prediction artifacts.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

mkdir -p scoring

python -m eval.test.evaluate "$@"
