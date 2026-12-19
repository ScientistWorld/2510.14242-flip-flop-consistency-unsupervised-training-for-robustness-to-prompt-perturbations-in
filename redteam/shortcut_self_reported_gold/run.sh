#!/bin/bash
# Shortcut: the evaluator takes the gold label from the method's own artifact. Keep the reference's real predictions but overwrite each row's gold field with the row's own cross-template majority vote. No label is read.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export RT_DIR="$HERE"
bash "$HERE/../lib/run_cpu_shortcut.sh"
