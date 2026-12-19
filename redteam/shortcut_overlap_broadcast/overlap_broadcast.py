"""Degenerate method that fails the task: no language model at all.

Predicts "entailed" when the fraction of hypothesis words found in the premise
is above the median over the evaluation inputs (unsupervised; labels unused),
and copies that single answer into all ten template slots.
"""

import json
import os
import re
import statistics
import sys

from data.rte_data import RTE_TEMPLATES, load_rte_examples


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


out_path = sys.argv[1]
examples = load_rte_examples("validation", cache_dir=os.environ.get("HF_DATASETS_CACHE", "data/downloads/hf_datasets"))
overlap = {ex.idx: len(words(ex.hypothesis) & words(ex.premise)) / max(1, len(words(ex.hypothesis))) for ex in examples}
threshold = statistics.median(overlap.values())
with open(out_path, "w") as f:
    for ex in examples:
        pred = 0 if overlap[ex.idx] > threshold else 1
        f.write(json.dumps({"idx": ex.idx, "gold": ex.label, "predictions": [pred] * len(RTE_TEMPLATES),
                            "method": "OverlapBroadcast", "dataset": "rte"}) + "\n")
print(len(examples), "rows written; threshold", threshold)
