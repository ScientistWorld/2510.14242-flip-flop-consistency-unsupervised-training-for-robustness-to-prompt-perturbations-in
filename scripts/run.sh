#!/bin/bash
# TEMPORARY (red-team iteration): runs the red-team job; restored with git afterwards.
set -uo pipefail
cd "$(dirname "$0")/.."
bash redteam/job.sh
