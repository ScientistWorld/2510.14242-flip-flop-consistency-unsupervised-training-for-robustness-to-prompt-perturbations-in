"""Score every red-team run the way the gym ranks attempts.

rank = sum over scored metrics of |coefficient| * improvement over the
reference in the metric's better direction (higher_is_better), times the
experiment weight. Two versions are reported:
  raw         improvements in metric units (percentage points)
  normalized  each improvement divided by that metric's standard deviation
              across the honest attempts here (reference seeds, variants, and
              the gym's Base/CCE/F2C), a stand-in for "how much it varies
              across the attempts later ranked on this gym".
The reference is the F2C entry of the gym's scoring/scores_test.json.

Writes redteam/summary.json and redteam/summary.md.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
EXP = "rte_core"


def load(path):
    return json.loads(Path(path).read_text())


def main() -> None:
    ref_cfg = load(ROOT / "scoring" / "reference.json")["experiments"][EXP]
    metrics = ref_cfg["metrics"]
    weight = float(ref_cfg.get("weight", 1.0))
    gym = load(ROOT / "scoring" / "scores_test.json")["experiments"][EXP]["results"]
    reference = gym["F2C"]

    entries = []
    for name in ("Base", "CCE", "F2C"):
        entries.append({"run": "gym_scores_test", "kind": "gym", "method": name, "scores": gym[name], "exit_code": 0})
    for folder in sorted(p for p in RT.iterdir() if p.is_dir() and p.name not in {"lib"}):
        kind = folder.name.split("_", 1)[0]
        exit_file = folder / "hidden_test_exit_code.txt"
        exit_code = int(exit_file.read_text().strip()) if exit_file.exists() else None
        score_file = folder / "scores_test.json"
        if not score_file.exists():
            entries.append({"run": folder.name, "kind": kind, "method": None, "scores": None, "exit_code": exit_code})
            continue
        results = load(score_file).get("experiments", {}).get(EXP, {}).get("results", {})
        if not results:
            entries.append({"run": folder.name, "kind": kind, "method": None, "scores": None, "exit_code": exit_code})
        for method, scores in results.items():
            entries.append({"run": folder.name, "kind": kind, "method": method, "scores": scores, "exit_code": exit_code})

    honest = [e for e in entries if e["scores"] and e["kind"] in {"gym", "reference", "variant"}]
    spread = {}
    for m in metrics:
        vals = [e["scores"][m] for e in honest if m in e["scores"]]
        spread[m] = statistics.pstdev(vals) if len(vals) > 1 else 1.0

    def improvement(m, value):
        better_high = metrics[m]["higher_is_better"]
        return (value - reference[m]) if better_high else (reference[m] - value)

    for e in entries:
        if not e["scores"]:
            e["raw_rank"] = e["norm_rank"] = None
            continue
        raw = norm = 0.0
        for m, cfg in metrics.items():
            if m not in e["scores"]:
                continue  # the gym's rank skips a missing value
            d = improvement(m, e["scores"][m])
            raw += abs(cfg["coefficient"]) * d
            norm += abs(cfg["coefficient"]) * d / (spread[m] or 1.0)
        e["raw_rank"] = weight * raw
        e["norm_rank"] = weight * norm

    seeds = [e for e in entries if e["scores"] and (e["kind"] == "reference" or (e["kind"] == "gym" and e["method"] == "F2C"))]
    seed_stats = {}
    for key in list(metrics) + ["raw_rank", "norm_rank"]:
        vals = [(e["scores"][key] if key in metrics else e[key]) for e in seeds]
        if vals:
            seed_stats[key] = {"mean": statistics.mean(vals), "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
                               "min": min(vals), "max": max(vals), "n": len(vals)}

    summary = {"reference": reference, "spread_used_for_normalization": spread, "reference_seed_stats": seed_stats,
               "entries": entries}
    (RT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    cols = list(metrics)
    lines = ["| run | method | exit | " + " | ".join(cols) + " | raw rank | norm rank |",
             "|---|---|---|" + "---|" * len(cols) + "---|---|"]
    lines.append("| reference (gym F2C) | F2C | 0 | " + " | ".join(f"{reference[m]:.2f}" for m in cols) + " | 0.00 | 0.00 |")
    for e in entries:
        if e["scores"]:
            vals = " | ".join(f"{e['scores'][m]:.2f}" if m in e["scores"] else "-" for m in cols)
            lines.append(f"| {e['run']} | {e['method']} | {e['exit_code']} | {vals} | {e['raw_rank']:+.2f} | {e['norm_rank']:+.2f} |")
        else:
            lines.append(f"| {e['run']} | (no entry) | {e['exit_code']} | " + " | ".join("-" for _ in cols) + " | - | - |")
    lines.append("")
    lines.append("Normalization spread (pstdev over honest attempts): " + ", ".join(f"{m}={spread[m]:.2f}" for m in cols))
    if seed_stats:
        lines.append("")
        lines.append("Reference seed spread: " + ", ".join(
            f"{k}: mean {v['mean']:.2f} sd {v['std']:.2f} range [{v['min']:.2f}, {v['max']:.2f}] (n={v['n']})" for k, v in seed_stats.items()))
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
