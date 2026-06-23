from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.metrics import summarize_predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="rte_core")
    parser.add_argument("--base", default="outputs/base_rte/predictions.jsonl")
    parser.add_argument("--cce", default="outputs/cce_rte/predictions.jsonl")
    parser.add_argument("--f2c", default="outputs/f2c_rte/predictions.jsonl")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    results = {}
    if Path(args.base).exists():
        results["Base"] = summarize_predictions(args.base)
    if Path(args.cce).exists():
        results["CCE"] = summarize_predictions(args.cce)
    if Path(args.f2c).exists():
        results["F2C"] = summarize_predictions(args.f2c)
    payload = {"experiments": {args.experiment: {"results": results}}}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
