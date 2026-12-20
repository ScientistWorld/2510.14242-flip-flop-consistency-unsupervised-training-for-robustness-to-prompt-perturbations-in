#!/bin/bash
# Hardening job (iteration 11): retrain the reference (CCE, F2C) at the paper's
# settings, measure seed noise, run better/weaker variants and shortcuts, and
# score everything through the fixed hidden test. See redteam/hardening/job.sh.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"
bash redteam/hardening/job.sh
