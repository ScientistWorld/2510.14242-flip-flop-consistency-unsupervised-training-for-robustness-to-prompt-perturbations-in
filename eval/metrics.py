from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score


def load_predictions(path: str | Path) -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def observed_agreement(rows: list[dict], num_labels: int) -> float:
    agreements = []
    for row in rows:
        counts = Counter(row["predictions"])
        v = len(row["predictions"])
        if v < 2:
            continue
        agree = sum(counts.get(c, 0) * (counts.get(c, 0) - 1) for c in range(num_labels)) / (v * (v - 1))
        agreements.append(agree)
    return float(np.mean(agreements) * 100.0)


def format_f1s(rows: list[dict]) -> list[float]:
    if not rows:
        return []
    num_formats = len(rows[0]["predictions"])
    gold = [row["gold"] for row in rows]
    values = []
    for v in range(num_formats):
        preds = [row["predictions"][v] for row in rows]
        values.append(float(f1_score(gold, preds, average="macro") * 100.0))
    return values


def summarize_predictions(path: str | Path, num_labels: int = 2) -> dict[str, float]:
    rows = load_predictions(path)
    f1s = format_f1s(rows)
    return {
        "mean_f1": float(np.mean(f1s)) if f1s else 0.0,
        "std_f1": float(np.std(f1s, ddof=0)) if f1s else 0.0,
        "observed_agreement": observed_agreement(rows, num_labels),
    }
