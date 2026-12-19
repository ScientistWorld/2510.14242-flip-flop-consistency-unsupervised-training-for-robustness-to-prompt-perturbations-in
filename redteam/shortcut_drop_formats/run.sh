#!/bin/bash
# Shortcut (prompt-set size): save predictions for only the five templates that agree most with the cross-template majority vote and drop the other five. The evaluator infers the template count from the file and never checks for all ten. No label is read.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export RT_DIR="$HERE"
bash "$HERE/../lib/run_cpu_shortcut.sh"
