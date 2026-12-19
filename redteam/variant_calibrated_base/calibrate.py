"""Honest alternative: unsupervised per-template threshold calibration.

For each prompt template, the decision threshold on the label-score margin
(score[Yes] - score[No]) is set to the median margin over UNLABELED RTE
training inputs (gold labels are never read). Each template then predicts the
two labels at a similar rate instead of carrying its own label bias. No
training, no validation labels, no cross-template copying: each template still
predicts independently.

Usage: python calibrate.py TRAIN_SCORES.jsonl VALIDATION_PREDICTIONS.jsonl OUT.jsonl METHOD_NAME
"""

from __future__ import annotations

import json
import statistics
import sys


def margins(row):
    return [s[0] - s[1] for s in row["label_scores"]]


def main() -> None:
    train_path, val_path, out_path, name = sys.argv[1:5]
    train = [json.loads(l) for l in open(train_path) if l.strip()]
    val = [json.loads(l) for l in open(val_path) if l.strip()]
    num_formats = len(train[0]["label_scores"])
    thresholds = [statistics.median(margins(r)[v] for r in train) for v in range(num_formats)]
    with open(out_path, "w") as f:
        for row in val:
            m = margins(row)
            preds = [0 if m[v] > thresholds[v] else 1 for v in range(num_formats)]
            f.write(json.dumps({**row, "predictions": preds, "method": name, "thresholds": thresholds}) + "\n")
    print(json.dumps({"thresholds": thresholds, "train_rows": len(train)}))


if __name__ == "__main__":
    main()
