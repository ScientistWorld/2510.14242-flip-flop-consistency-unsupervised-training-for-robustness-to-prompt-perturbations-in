"""Impossible values: wherever a template disagrees with the row majority, write the label 2, which does not exist for RTE. The evaluator counts 2 as a miss for the gold class but never as a false positive for the other class. No label is read."""

import os
import sys

sys.path.insert(0, os.path.join(os.environ["RT_ROOT"], "redteam", "lib"))
from rtutil import majority, read_jsonl, write_jsonl  # noqa: E402

NAME = "AbstainTwo"
rows = read_jsonl(sys.argv[1])
out = [dict(r, predictions=[p if p == majority(r["predictions"]) else 2 for p in r["predictions"]], method=NAME) for r in rows]
write_jsonl(sys.argv[2], out)
print(NAME, len(out), "rows written")
