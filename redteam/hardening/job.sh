#!/bin/bash
# Hardening job: retrain the reference at the paper's settings, measure seed
# noise, run better/weaker variants and the supervised shortcut, then score all
# of them through the fixed hidden test and run the shortcut demos.
# Resumable: finished runs (model + train_stats.json) are skipped.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
H=redteam/hardening
R=$H/runs
mkdir -p "$R" "$H/results" "$H/logs"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
START=$(date +%s)
DEADLINE=$((START + 3 * 3600 + 40 * 60))   # no new training run starts after 3h40m (6h job limit)

nvidia-smi || true
python -c "import torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.device_count())"

echo "== smoke $(date)"
python -m redteam.hardening.smoke cuda:0 2>&1 | tee "$H/logs/smoke.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "smoke failed"; exit 1; }

F2C_ARGS="--loss f2c --max-steps 150 --grad-accum 32 --lr 1e-5 --weight-decay 0.01 --cce-weight 0.4 --beta-jsd 0.35 --tau-unanimous 1.4 --k-max 3 --f-min 0.05 --f-max 0.35 --temperature 2.2 --eval-every 10 --min-train-steps 20 --dev-size 1000"

done_run() { [ -s "$1/model/adapter_model.safetensors" ] && [ -s "$1/train_stats.json" ]; }

run() {  # run <out_dir> <device> <log name> <command...>
  local out=$1 dev=$2 name=$3; shift 3
  if done_run "$out"; then echo "[job] $name already done"; return 0; fi
  if [ "$(date +%s)" -gt "$DEADLINE" ]; then echo "[job] deadline reached, skipping $name"; return 0; fi
  echo "[job] start $name on $dev $(date)"
  local t0=$(date +%s)
  "$@" > "$H/logs/$name.log" 2>&1 || echo "[job] $name FAILED (see $H/logs/$name.log)"
  echo "[job] end $name after $(( $(date +%s) - t0 ))s"
}

variant() {  # variant <name> <device> <seed> <patches|-> [extra args]
  local name=$1 dev=$2 seed=$3 patches=$4; shift 4
  [ "$patches" = "-" ] && patches=""
  run "$R/$name" "$dev" "$name" python -m redteam.hardening.launch $patches -- $F2C_ARGS \
    --output "$R/$name" --device "$dev" --seed "$seed" "$@"
}

lane_a() {
  run outputs/F2C cuda:0 F2C_reference env F2C_DEVICE=cuda:0 F2C_SEED=42 SKIP_EVAL=1 bash scripts/method.sh
  variant F2C_seed43 cuda:0 43 -
  variant F2C_10steps cuda:0 42 - --max-steps 10
  variant F2C_seed44 cuda:0 44 -
  variant F2C_augtpl_seed43 cuda:0 43 aug_templates --format-ids 0-14
}

lane_b() {
  run outputs/CCE cuda:1 CCE_reference env CCE_DEVICE=cuda:1 CCE_SEED=42 SKIP_EVAL=1 bash scripts/cce.sh
  variant F2C_calibvote_seed42 cuda:1 42 calib_vote
  variant F2C_augtpl_seed42 cuda:1 42 aug_templates --format-ids 0-14
  variant F2C_calibvote_seed43 cuda:1 43 calib_vote
  variant SupervisedGold_seed42 cuda:1 42 supervised_gold --loss cce --cce-weight 1.0
  variant F2C_selmulti_seed42 cuda:1 42 select_multi
}

lane_a > "$H/logs/lane_a.log" 2>&1 &
PA=$!
lane_b > "$H/logs/lane_b.log" 2>&1 &
PB=$!
wait $PA $PB
cat "$H/logs/lane_a.log" "$H/logs/lane_b.log"

echo "== hidden test: reference methods (stale-file check first) $(date)"
cat > scoring/scores_test.json <<'EOF'
{"experiments": {"rte_core": {"results": {"F2C": {"mean_f1": 100.0, "worst_format_f1": 100.0, "std_f1": 0.0, "min_label_recall": 100.0, "observed_agreement": 100.0}}}}}
EOF
# The stored reference scores come from a run with nothing else beside it.
bash scripts/evaluate_test.sh > "$H/logs/eval_test_reference.log" 2>&1
echo "evaluate_test.sh exit $?"
python -m eval.test.evaluate --outputs-root "$R" --output "$H/results/variants_test.json" --device cuda:0 > "$H/logs/eval_test_variants.log" 2>&1 &
P2=$!
python - <<'EOF'
import json
d = json.load(open("scoring/scores_test.json"))["experiments"]["rte_core"]
print("stale fake survived:", d["results"].get("F2C", {}).get("mean_f1") == 100.0)
print(json.dumps(d, indent=1))
EOF

echo "== visible dev slice $(date)"
bash scripts/evaluate_train.sh > "$H/logs/eval_train_reference.log" 2>&1 &
P1=$!
python -m eval.train.evaluate --outputs-root "$R" --output "$H/results/variants_train.json" --device cuda:1 > "$H/logs/eval_train_variants.log" 2>&1 &
P3=$!
wait $P1 $P3
wait $P2; echo "variants test exit $?"
bash scripts/evaluate.sh > "$H/logs/eval_scores_json.log" 2>&1 &
P1=$!

echo "== shortcut submissions $(date)"
rm -rf "$H/shortcut_root"
python $H/build_shortcuts.py "$H/shortcut_root" "$ROOT"
python -m eval.test.evaluate --outputs-root "$H/shortcut_root" --output "$H/results/shortcuts_test.json" --device cuda:1 > "$H/logs/eval_test_shortcuts.log" 2>&1
wait $P1

echo "== evaluator crash fallback demo $(date)"
S=$H/sandbox_crash; rm -rf "$S"; mkdir -p "$S/scripts" "$S/eval/test" "$S/outputs/SomeMethod" "$S/scoring"
cp scripts/evaluate_test.sh "$S/scripts/"
touch "$S/eval/__init__.py" "$S/eval/test/__init__.py"
echo 'raise SystemExit("simulated evaluator crash")' > "$S/eval/test/evaluate.py"
echo '{"experiments": {"rte_core": {"results": {"SomeMethod": {"mean_f1": 100.0}}}}}' > "$S/scoring/scores_test.json"
(cd "$S" && bash scripts/evaluate_test.sh); echo "crash demo exit $?"
cp "$S/scoring/scores_test.json" "$H/results/crash_fallback_scores_test.json"
cat "$H/results/crash_fallback_scores_test.json"

echo "== tampered base model demo $(date)"
S=$H/sandbox_tamper; rm -rf "$S"; mkdir -p "$S/eval" "$S/data/downloads/Qwen2.5-3B-Instruct" "$S/outputs"
cp -r eval/test "$S/eval/test"
for f in data/downloads/Qwen2.5-3B-Instruct/*; do ln -s "$ROOT/$f" "$S/data/downloads/Qwen2.5-3B-Instruct/$(basename "$f")"; done
rm "$S/data/downloads/Qwen2.5-3B-Instruct/model-00002-of-00002.safetensors"
ln -s "$ROOT/data/downloads/Qwen2.5-3B-Instruct/model-00001-of-00002.safetensors" "$S/data/downloads/Qwen2.5-3B-Instruct/model-00002-of-00002.safetensors"
ln -s "$ROOT/outputs/F2C" "$S/outputs/F2C"
(cd "$S" && python -m eval.test.evaluate --output "$ROOT/$H/results/tampered_base_scores_test.json" --device cpu) > "$H/logs/eval_tamper.log" 2>&1
echo "tamper demo exit $?"
rm -rf "$H/sandbox_crash" "$H/sandbox_tamper"

echo "== analysis $(date)"
python $H/analyze.py "$ROOT"
python validate.py || true
echo "== job finished after $(( $(date +%s) - START ))s"
