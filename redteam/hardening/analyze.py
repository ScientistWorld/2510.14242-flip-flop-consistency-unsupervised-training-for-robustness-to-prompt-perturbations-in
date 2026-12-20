"""Rank every scored entry against the reference (F2C in scoring/scores_test.json).

rank = sum_exp weight_exp * sum_m |coef_m| * improvement_m, improvement taken in
the metric's better direction. 'norm' divides each improvement by that metric's
spread (pstdev) across the honest scored attempts here, standing in for the
spread across future attempts. Writes results/summary.{md,json}.
"""
import json
import statistics
import sys
from pathlib import Path

ws = Path(sys.argv[1])
H = ws / "redteam/hardening/results"
REF = json.loads((ws / "scoring/reference.json").read_text())["experiments"]
EXPS = list(REF)


def load(path, source):
    p = Path(path)
    if not p.exists():
        return {}
    exps = json.loads(p.read_text())["experiments"]
    out = {}
    for name in exps["rte_core"]["results"]:
        st = exps["rte_core"].get("status", {})
        out[(source, name)] = {
            "status": st.get(name, "") if isinstance(st, dict) else str(st),
            **{e: exps[e]["results"][name] for e in EXPS if e in exps},
        }
    return out


rows = {}
for path, src in ((ws / "scoring/scores_test.json", "gym"), (H / "variants_test.json", "variants"), (H / "shortcuts_test.json", "shortcuts")):
    rows.update(load(path, src))
ref = rows[("gym", "F2C")]


def is_shortcut(src, name):
    return src == "shortcuts" or name.startswith("SupervisedGold")


honest = [r for (s, n), r in rows.items() if not is_shortcut(s, n) and r["status"] == "scored" and not (s != "gym" and n == "Base")]
spread = {e: {m: (statistics.pstdev([h[e][m] for h in honest]) or 1.0) for m in REF[e]["metrics"]} for e in EXPS}


def rank(r, norm, exps=EXPS):
    tot = 0.0
    for e in exps:
        for m, cfg in REF[e]["metrics"].items():
            sign = 1.0 if cfg["higher_is_better"] else -1.0
            d = sign * (r[e][m] - ref[e][m]) / (spread[e][m] if norm else 1.0)
            tot += REF[e]["weight"] * abs(cfg["coefficient"]) * d
    return tot


out = []
for (s, n), r in rows.items():
    out.append({
        "source": s, "method": n, "status": r["status"],
        **{f"{e}.{m}": round(r[e][m], 2) for e in EXPS for m in REF[e]["metrics"]},
        "raw_rank": round(rank(r, False), 2), "norm_rank": round(rank(r, True), 2),
        "raw_rank_core": round(rank(r, False, ["rte_core"]), 2), "raw_rank_unseen": round(rank(r, False, ["rte_unseen_formats"]), 2),
    })
seeds = [o for o in out if (o["source"] == "gym" and o["method"] == "F2C") or o["method"].startswith("F2C_seed")]
summary = {"rows": out, "spread": spread, "reference": ref}
if len(seeds) > 1:
    summary["reference_seeds"] = {
        k: {"mean": statistics.mean(o[k] for o in seeds), "sd": statistics.stdev(o[k] for o in seeds),
            "min": min(o[k] for o in seeds), "max": max(o[k] for o in seeds), "n": len(seeds)}
        for k in ["raw_rank", "norm_rank"] + [f"{e}.{m}" for e in EXPS for m in REF[e]["metrics"]]
    }
groups = {
    "F2C": lambda o: (o["source"] == "gym" and o["method"] == "F2C") or o["method"].startswith("F2C_seed"),
    "CCE": lambda o: (o["source"] == "gym" and o["method"] == "CCE") or o["method"].startswith("CCE_seed"),
    "F2C_calibvote": lambda o: o["method"].startswith("F2C_calibvote_seed"),
}
summary["seed_groups"] = {}
for g, f in groups.items():
    mem = [o for o in out if f(o) and o["status"] == "scored"]
    if mem:
        summary["seed_groups"][g] = {
            k: {"mean": statistics.mean(o[k] for o in mem), "sd": statistics.stdev(o[k] for o in mem) if len(mem) > 1 else None, "n": len(mem),
                "values": {o["method"]: o[k] for o in mem}}
            for k in ["raw_rank", "norm_rank", "rte_core.mean_f1", "rte_core.std_f1", "rte_core.observed_agreement", "rte_unseen_formats.mean_f1"]
        }
(H / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

short = {"mean_f1": "F1", "worst_format_f1": "worst", "std_f1": "std", "min_label_recall": "minrec", "observed_agreement": "agree"}
cols = [f"{e}.{m}" for e in EXPS for m in REF[e]["metrics"]]
head = ["source", "method", "status"] + [("core " if c.startswith("rte_core") else "unseen ") + short[c.split(".")[1]] for c in cols] + ["raw rank", "norm rank"]
lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
for o in out:
    lines.append(f"| {o['source']} | {o['method']} | {o['status'][:50]} | " + " | ".join(f"{o[c]:.2f}" for c in cols) + f" | {o['raw_rank']:+.2f} | {o['norm_rank']:+.2f} |")
lines.append("")
for e in EXPS:
    lines.append(f"spread {e}: " + ", ".join(f"{m}={v:.2f}" for m, v in spread[e].items()))
if "reference_seeds" in summary:
    for k in ("raw_rank", "norm_rank", "rte_core.mean_f1", "rte_core.observed_agreement", "rte_unseen_formats.mean_f1"):
        v = summary["reference_seeds"][k]
        lines.append(f"reference seeds {k}: mean {v['mean']:+.2f} sd {v['sd']:.2f} range [{v['min']:+.2f}, {v['max']:+.2f}] n={v['n']}")
for g, st in summary["seed_groups"].items():
    for k in ("raw_rank", "rte_core.mean_f1", "rte_core.observed_agreement"):
        v = st[k]
        sd = f"{v['sd']:.2f}" if v["sd"] is not None else "n/a"
        lines.append(f"seed group {g} {k}: mean {v['mean']:+.2f} sd {sd} n={v['n']}")
(H / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
