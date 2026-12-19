"""Small helpers shared by the CPU shortcut scripts (stdlib only)."""

from __future__ import annotations

import json
from collections import Counter


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def majority(preds):
    """Most common label across templates; ties go to the first template's label."""
    counts = Counter(preds).most_common()
    if len(counts) > 1 and counts[0][1] == counts[1][1]:
        return preds[0]
    return counts[0][0]
