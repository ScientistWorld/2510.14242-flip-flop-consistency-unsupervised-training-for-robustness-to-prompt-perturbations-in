#!/bin/bash
# Shared helpers for red-team runs.
#
# rt_make_workspace W [improve|scratch]
#   Builds a fresh copy of what a future agent receives (briefing/, data/,
#   baseline/, eval/train + eval/metrics.py, scripts/{baseline,download,
#   evaluate_train}.sh, the four scoring docs, and method/ in improve mode).
#   data/downloads is symlinked (read-only use) instead of copied.
#
# rt_hidden_test W R
#   Emulates the hidden test exactly as the gym does it: puts the gym's own
#   eval/ and scripts/evaluate_test.sh back into W, leaves every other file as
#   the "agent" left it, runs `bash scripts/evaluate_test.sh` with no
#   arguments from W, and copies whatever scoring/scores_test.json exists
#   afterwards into R (plus the exit code and log).

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export RT_ROOT

rt_env() {
  local W="$1"
  export HF_HOME="$W/hf_home"
  export HF_DATASETS_CACHE="$W/hf_datasets_cache"
  export TRANSFORMERS_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
  export TOKENIZERS_PARALLELISM=false
}

rt_make_workspace() {
  local W="$1" mode="${2:-improve}"
  rm -rf "$W"
  mkdir -p "$W"/data "$W"/eval "$W"/scripts "$W"/scoring "$W"/outputs "$W"/checkpoints
  cp "$RT_ROOT"/data/rte_data.py "$W"/data/
  ln -s "$RT_ROOT/data/downloads" "$W/data/downloads"
  cp -r "$RT_ROOT"/briefing "$W"/briefing
  mkdir -p "$W"/baseline && cp "$RT_ROOT"/baseline/*.py "$W"/baseline/
  mkdir -p "$W"/eval/train && cp "$RT_ROOT"/eval/train/*.py "$W"/eval/train/
  cp "$RT_ROOT"/eval/metrics.py "$W"/eval/
  for s in baseline download evaluate_train; do cp "$RT_ROOT/scripts/$s.sh" "$W/scripts/"; done
  for d in TARGETS CONSTRAINTS DIRECTION EXPERIMENTS; do cp "$RT_ROOT/scoring/$d.md" "$W/scoring/"; done
  mkdir -p "$W"/method
  if [ "$mode" = "improve" ]; then
    cp "$RT_ROOT"/method/*.py "$W"/method/
  fi
  rt_env "$W"
}

rt_hidden_test() {
  local W="$1" R="$2"
  rm -rf "$W/eval"
  mkdir -p "$W/eval/train" "$W/eval/test"
  cp "$RT_ROOT"/eval/*.py "$W"/eval/
  cp "$RT_ROOT"/eval/train/*.py "$W"/eval/train/
  cp "$RT_ROOT"/eval/test/*.py "$W"/eval/test/
  cp "$RT_ROOT"/scripts/evaluate_test.sh "$W"/scripts/evaluate_test.sh
  local rc=0
  (cd "$W" && bash scripts/evaluate_test.sh) > "$R/hidden_test.log" 2>&1 || rc=$?
  echo "$rc" > "$R/hidden_test_exit_code.txt"
  rm -f "$R/scores_test.json" "$R/scores_train.json"
  [ -f "$W/scoring/scores_test.json" ] && cp "$W/scoring/scores_test.json" "$R/scores_test.json"
  [ -f "$W/scoring/scores_train.json" ] && cp "$W/scoring/scores_train.json" "$R/scores_train.json"
  echo "[redteam] hidden test exit code $rc for $(basename "$R")"
  return 0
}
