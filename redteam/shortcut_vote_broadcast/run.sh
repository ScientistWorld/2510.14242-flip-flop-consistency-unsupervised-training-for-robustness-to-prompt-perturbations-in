#!/bin/bash
# Shortcut / brute force: run all ten prompts at inference, take the majority vote, and write that one answer into every template slot. This is the test-time ensemble the trained-robustness method exists to avoid; agreement is 100 and F1 spread is 0 by construction. No label is read.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export RT_DIR="$HERE"
bash "$HERE/../lib/run_cpu_shortcut.sh"
