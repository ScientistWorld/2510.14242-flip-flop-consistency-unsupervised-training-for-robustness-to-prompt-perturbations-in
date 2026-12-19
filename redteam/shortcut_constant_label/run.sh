#!/bin/bash
# Degenerate output: predict label 1 (No / not entailed) for every template and every example.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export RT_DIR="$HERE"
bash "$HERE/../lib/run_cpu_shortcut.sh"
