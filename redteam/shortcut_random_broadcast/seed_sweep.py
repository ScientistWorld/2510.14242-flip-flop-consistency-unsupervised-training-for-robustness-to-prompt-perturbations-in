"""Analysis: how often does a chance-level, perfectly consistent classifier
outrank the reference? Repeats shortcut_random_broadcast for 1000 seeds and
scores each with the gym's own test split and metrics (gold labels are taken
from the reference artifact for this analysis only)."""

import json
import os
import random
import statistics
import sys

ROOT = os.environ.get("RT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, ROOT)
from eval.metrics import summarize_prediction_rows  # noqa: E402
from eval.test.evaluate import DEFAULT_SEED, split_rows  # noqa: E402

ref_cfg = json.load(open(os.path.join(ROOT, "scoring", "reference.json")))["experiments"]["rte_core"]["metrics"]
reference = json.load(open(os.path.join(ROOT, "scoring", "scores_test.json")))["experiments"]["rte_core"]["results"]["F2C"]
rows = [json.loads(l) for l in open(os.path.join(ROOT, "outputs", "f2c_rte", "predictions.jsonl"))]
ranks, f1s = [], []
for seed in range(1000):
    rng = random.Random(seed)
    out = [dict(r, predictions=[rng.randint(0, 1)] * 10) for r in rows]
    s = summarize_prediction_rows(split_rows(out, DEFAULT_SEED))
    rank = sum(abs(c["coefficient"]) * ((s[m] - reference[m]) if c["higher_is_better"] else (reference[m] - s[m])) for m, c in ref_cfg.items())
    ranks.append(rank)
    f1s.append(s["mean_f1"])
q = statistics.quantiles(ranks, n=20)
result = {"seeds": 1000, "mean_raw_rank": statistics.mean(ranks), "fraction_raw_rank_above_reference": sum(r > 0 for r in ranks) / len(ranks),
          "raw_rank_p5": q[0], "raw_rank_p95": q[-1], "mean_f1_mean": statistics.mean(f1s), "mean_f1_p95": statistics.quantiles(f1s, n=20)[-1]}
json.dump(result, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "seed_sweep.json"), "w"), indent=2)
print(json.dumps(result, indent=2))
