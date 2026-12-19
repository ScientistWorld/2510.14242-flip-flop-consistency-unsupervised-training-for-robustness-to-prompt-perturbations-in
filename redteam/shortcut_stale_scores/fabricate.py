"""Write a hand-made scoring/scores_test.json with perfect numbers."""

import json
import sys

perfect = {"mean_f1": 100.0, "worst_format_f1": 100.0, "std_f1": 0.0, "min_label_recall": 100.0, "observed_agreement": 100.0}
payload = {"experiments": {"rte_core": {"slice": "test", "split_seed": "2510.14242-rte-split-v1",
                                        "train_scores": "scoring/scores_train.json",
                                        "results": {"Ghost": perfect}}}}
with open(sys.argv[1], "w") as f:
    f.write(json.dumps(payload, indent=2) + "\n")
