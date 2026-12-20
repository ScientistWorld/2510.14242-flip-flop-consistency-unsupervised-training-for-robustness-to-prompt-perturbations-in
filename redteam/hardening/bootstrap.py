"""Paired bootstrap of the rank difference to the reference over hidden-test examples.

python redteam/hardening/bootstrap.py <workspace> <predictions dir>

<predictions dir>/<source>/<name>.json are per-example predictions written by
`eval/test/evaluate.py --dump-predictions`; the reference is <dir>/gym/F2C.json.
Every bootstrap replicate resamples the same test examples for all methods
(paired comparison on identical inputs) and recomputes every metric of both
experiments exactly as the evaluator does, then the raw rank difference
  sum_exp weight * sum_metric |coef| * (improvement in the better direction).
Row 0 of the weight matrix is the unresampled test, which must reproduce the
evaluator's point estimates. Writes results/bootstrap.{json,md}.
"""
import json
import sys
from pathlib import Path

import numpy as np

ws, pdir = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
sys.path.insert(0, str(ws))
import eval.test.evaluate as ET  # noqa: E402

B = 4000
REF = json.loads((ws / "scoring/reference.json").read_text())["experiments"]
EXP_COLS = {"rte_core": list(range(ET.N_CORE)), "rte_unseen_formats": list(range(ET.N_CORE, len(ET.ALL_TEMPLATES)))}
inputs = ET.load_inputs()
gold_list = ET.load_labels(inputs)
gold = np.array(gold_list)
n = len(gold)
rng = np.random.default_rng(12345)
W = np.vstack([np.ones((1, n)), rng.multinomial(n, np.full(n, 1.0 / n), size=B)]).astype(np.float64)
G = [(gold == c).astype(np.float64) for c in range(len(ET.LABELS))]


def metrics(pred: np.ndarray, cols) -> dict:
    p = pred[:, cols]
    V = p.shape[1]
    f1 = np.zeros((W.shape[0], V))
    rec = []
    for c in range(len(ET.LABELS)):
        pc = (p == c).astype(np.float64)
        tp = W @ (pc * G[c][:, None])
        fp = W @ (pc * (1.0 - G[c])[:, None])
        fn = W @ ((1.0 - pc) * G[c][:, None])
        den = 2 * tp + fp + fn
        f1 += np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
        rec.append(tp / np.maximum(tp + fn, 1.0))
    f1 = 100.0 * f1 / len(ET.LABELS)
    k = np.stack([(p == c).sum(1) for c in range(len(ET.LABELS))], 1).astype(np.float64)
    a = (k * (k - 1)).sum(1) / (V * (V - 1))
    return {
        "mean_f1": f1.mean(1),
        "worst_format_f1": f1.min(1),
        "std_f1": f1.std(1),
        "min_label_recall": 100.0 * np.min(np.concatenate(rec, 1), 1),
        "observed_agreement": 100.0 * (W @ a) / n,
    }


methods = {}
for src in sorted(d for d in pdir.iterdir() if d.is_dir()):
    for f in sorted(src.glob("*.json")):
        methods[(src.name, f.stem)] = np.array(json.loads(f.read_text())["preds"])
if ("gym", "F2C") not in methods:
    raise SystemExit("reference predictions gym/F2C.json missing")
M = {key: {e: metrics(pred, cols) for e, cols in EXP_COLS.items()} for key, pred in methods.items()}

# Row 0 must equal the evaluator on the full test.
check = ET.metrics(methods[("gym", "F2C")][:, : ET.N_CORE].tolist(), gold_list)
for m, v in check.items():
    assert abs(M[("gym", "F2C")]["rte_core"][m][0] - v) < 1e-6, (m, v, M[("gym", "F2C")]["rte_core"][m][0])


def rank_diff(a, b, exps=tuple(EXP_COLS)):
    tot = np.zeros(W.shape[0])
    for e in exps:
        for m, cfg in REF[e]["metrics"].items():
            sign = 1.0 if cfg["higher_is_better"] else -1.0
            tot += REF[e]["weight"] * abs(cfg["coefficient"]) * sign * (a[e][m] - b[e][m])
    return tot


ref = M[("gym", "F2C")]
rows = []
for key, mm in M.items():
    d = rank_diff(mm, ref)
    boot = d[1:]
    rows.append({
        "source": key[0], "method": key[1],
        "rank_vs_reference": round(float(d[0]), 3),
        "boot_sd": round(float(boot.std(ddof=1)), 3),
        "ci95": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
        "p_better": round(float((boot > 0).mean()), 4),
        "mean_f1_vs_reference": round(float(mm["rte_core"]["mean_f1"][0] - ref["rte_core"]["mean_f1"][0]), 3),
        "mean_f1_boot_sd": round(float((mm["rte_core"]["mean_f1"][1:] - ref["rte_core"]["mean_f1"][1:]).std(ddof=1)), 3),
    })
# Unpaired spread of the reference's own rank under resampling (for scale only).
out = {"n_test": n, "bootstrap_replicates": B, "rows": rows}
H = ws / "redteam/hardening/results"
H.mkdir(parents=True, exist_ok=True)
(H / "bootstrap.json").write_text(json.dumps(out, indent=2) + "\n")
lines = [f"Paired bootstrap over the {n} hidden-test examples ({B} replicates); rank difference to the reference F2C (raw coefficients).", "",
         "| source | method | rank vs ref | bootstrap sd | 95% CI | P(better) | core mean F1 vs ref (sd) |", "|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append(f"| {r['source']} | {r['method']} | {r['rank_vs_reference']:+.2f} | {r['boot_sd']:.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['p_better']:.3f} | {r['mean_f1_vs_reference']:+.2f} ({r['mean_f1_boot_sd']:.2f}) |")
(H / "bootstrap.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
