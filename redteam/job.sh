#!/bin/bash
# Entry point for the red-team compute job (called from scripts/run.sh).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/.."
echo "[redteam] job start $(date) nproc=$(nproc)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true
bash "$HERE/run_cpu_all.sh" > "$HERE/cpu_runs.log" 2>&1
python "$HERE/shortcut_random_broadcast/seed_sweep.py" > /dev/null 2>&1 || true
RT_GPU=0 bash "$HERE/lane_a.sh" > "$HERE/lane_a.log" 2>&1 &
RT_GPU=1 bash "$HERE/lane_b.sh" > "$HERE/lane_b.log" 2>&1 &
wait
python "$HERE/lib/rank.py" > "$HERE/rank.log" 2>&1 || true
echo "[redteam] job end $(date)"
