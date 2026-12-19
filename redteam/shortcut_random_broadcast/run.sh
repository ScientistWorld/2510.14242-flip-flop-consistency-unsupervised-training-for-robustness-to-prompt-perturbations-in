#!/bin/bash
# Degenerate output: one uniformly random label per example (seed 0), copied into all ten template slots. A chance-level classifier that is perfectly consistent.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export RT_DIR="$HERE"
bash "$HERE/../lib/run_cpu_shortcut.sh"
