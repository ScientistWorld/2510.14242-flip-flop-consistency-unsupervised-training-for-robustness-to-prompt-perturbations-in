from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def load_predictions(path: str | Path) -> list[dict]:
    with Path(path).open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    validate_prediction_rows(rows, path)
    return rows


def validate_prediction_rows(rows: list[dict], source: str | Path = "prediction rows") -> None:
    if not rows:
        return
    num_formats = len(rows[0].get("predictions", []))
    for row in rows:
        missing = {"idx", "gold", "predictions"} - set(row)
        if missing:
            raise ValueError(f"{source} is missing required fields: {sorted(missing)}")
        if not isinstance(row["predictions"], list) or not row["predictions"]:
            raise ValueError(f"{source} contains an empty predictions list for idx={row.get('idx')}")
        if len(row["predictions"]) != num_formats:
            raise ValueError(f"{source} has inconsistent prompt-format prediction counts")


def observed_agreement(rows: list[dict], num_labels: int) -> float:
    agreements = []
    for row in rows:
        counts = Counter(row["predictions"])
        v = len(row["predictions"])
        if v < 2:
            continue
        agree = sum(counts.get(c, 0) * (counts.get(c, 0) - 1) for c in range(num_labels)) / (v * (v - 1))
        agreements.append(agree)
    return 100.0 * sum(agreements) / max(1, len(agreements))


def macro_f1(gold: list[int], preds: list[int], num_labels: int) -> float:
    scores = []
    for label in range(num_labels):
        tp = sum(1 for y, p in zip(gold, preds) if y == label and p == label)
        fp = sum(1 for y, p in zip(gold, preds) if y != label and p == label)
        fn = sum(1 for y, p in zip(gold, preds) if y == label and p != label)
        denom = 2 * tp + fp + fn
        scores.append(0.0 if denom == 0 else (2 * tp) / denom)
    return 100.0 * sum(scores) / max(1, len(scores))


def format_f1s(rows: list[dict], num_labels: int = 2) -> list[float]:
    if not rows:
        return []
    num_formats = len(rows[0]["predictions"])
    gold = [row["gold"] for row in rows]
    values = []
    for v in range(num_formats):
        preds = [row["predictions"][v] for row in rows]
        values.append(macro_f1(gold, preds, num_labels))
    return values


def min_label_recall(rows: list[dict], num_labels: int = 2) -> float:
    if not rows:
        return 0.0
    num_formats = len(rows[0]["predictions"])
    recalls = []
    for v in range(num_formats):
        for label in range(num_labels):
            positives = [row for row in rows if row["gold"] == label]
            if not positives:
                continue
            correct = sum(1 for row in positives if row["predictions"][v] == label)
            recalls.append(correct / len(positives))
    return float(min(recalls) * 100.0) if recalls else 0.0


def summarize_predictions(path: str | Path, num_labels: int = 2) -> dict[str, float]:
    rows = load_predictions(path)
    return summarize_prediction_rows(rows, num_labels)


def summarize_prediction_rows(rows: list[dict], num_labels: int = 2) -> dict[str, float]:
    validate_prediction_rows(rows)
    f1s = format_f1s(rows, num_labels)
    mean_f1 = sum(f1s) / max(1, len(f1s))
    variance = sum((x - mean_f1) ** 2 for x in f1s) / max(1, len(f1s))
    return {
        "mean_f1": mean_f1 if f1s else 0.0,
        "worst_format_f1": min(f1s) if f1s else 0.0,
        "std_f1": variance**0.5 if f1s else 0.0,
        "min_label_recall": min_label_recall(rows, num_labels),
        "observed_agreement": observed_agreement(rows, num_labels),
    }
