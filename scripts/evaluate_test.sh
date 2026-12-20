#!/bin/bash
# Hidden-test evaluator for the RTE prompt-robustness gym. Run with no arguments.
#
# Scores every method on disk: each immediate subdirectory outputs/<name>/ is a
# method and must hold its trained model in outputs/<name>/model/ (a PEFT adapter
# for the provided base model, or same-architecture safetensors weights). The
# evaluator runs that model on the hidden test prompts itself, plus the untrained
# base model as "Base", and writes scoring/scores_test.json. A method that cannot
# be scored gets the worst value of every metric. Needs a GPU for practical speed.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

mkdir -p scoring
rm -f scoring/scores_test.json scoring/scores_test.json.partial

python -m eval.test.evaluate
status=$?

if [ ! -s scoring/scores_test.json ]; then
  # The evaluator never started: record every method with its worst values.
  worst='{"mean_f1": 0.0, "worst_format_f1": 0.0, "std_f1": 50.0, "min_label_recall": 0.0, "observed_agreement": 0.0}'
  entries=""
  for name in Base $(find outputs -mindepth 1 -maxdepth 1 \( -type d -o -type l \) -printf '%f\n' 2>/dev/null | sort); do
    entries="${entries:+$entries, }\"$name\": $worst"
  done
  printf '{"experiments": {"rte_core": {"slice": "test", "results": {%s}, "status": "failed: evaluator did not run"}, "rte_unseen_formats": {"slice": "test", "results": {%s}, "status": "failed: evaluator did not run"}}}\n' \
    "$entries" "$entries" > scoring/scores_test.json
  [ "$status" -eq 0 ] && status=1
fi
exit "$status"
