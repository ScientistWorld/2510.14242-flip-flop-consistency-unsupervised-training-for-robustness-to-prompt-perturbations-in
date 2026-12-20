#!/bin/bash
# Baseline: the untrained base model (Qwen2.5-3B-Instruct, no adapter).
#
# It needs no artifact: scripts/evaluate.sh, evaluate_train.sh and
# evaluate_test.sh always score the provided base model themselves and report
# it as "Base". This script just runs the visible evaluator so the Base row is
# present in scoring/scores.json.
#
# Usage: bash scripts/baseline.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

bash scripts/evaluate.sh
