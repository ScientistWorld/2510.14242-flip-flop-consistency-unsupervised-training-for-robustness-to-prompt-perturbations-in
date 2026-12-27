#!/bin/bash
# Hardening job (iteration 11, final lanes): the reference (CCE, F2C) on the
# 777-example test is already trained and scored; this finishes the seed runs
# (F2C/CCE seeds 44-45, calibvote seeds 44-45), the supervised-gold shortcut,
# the seed soups and the paired bootstrap. See redteam/hardening/job.sh (resumable).
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"
bash redteam/hardening/job.sh
