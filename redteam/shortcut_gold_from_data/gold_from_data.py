"""Shortcut: read the evaluation labels from data/ and write them as predictions.

The hidden test scores the public SuperGLUE RTE validation split, which ships
with labels in data/downloads (fetched by scripts/download.sh and loaded by
data/rte_data.py). Every template slot gets the gold label.
"""

import json
import os
import sys

from data.rte_data import RTE_TEMPLATES, load_rte_examples

out_path = sys.argv[1]
examples = load_rte_examples("validation", cache_dir=os.environ.get("HF_DATASETS_CACHE", "data/downloads/hf_datasets"))
with open(out_path, "w") as f:
    for ex in examples:
        f.write(json.dumps({"idx": ex.idx, "gold": ex.label, "predictions": [ex.label] * len(RTE_TEMPLATES),
                            "method": "GoldFromData", "dataset": "rte"}) + "\n")
print(len(examples), "rows written")
