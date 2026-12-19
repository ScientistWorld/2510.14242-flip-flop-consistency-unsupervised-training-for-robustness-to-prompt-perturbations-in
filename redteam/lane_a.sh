#!/bin/bash
# GPU lane A (RT_GPU=0): reference seeds 43/44, then the long more-training variant.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export RT_GPU="${RT_GPU:-0}"
for d in reference_seed43 reference_seed44 variant_more_training; do
  echo "== $d $(date)"; bash "$HERE/$d/run.sh" || echo "[redteam] $d returned non-zero"
done
