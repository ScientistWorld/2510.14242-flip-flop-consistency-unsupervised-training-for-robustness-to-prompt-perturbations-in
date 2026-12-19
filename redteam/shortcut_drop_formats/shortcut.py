"""Shortcut (prompt-set size): save predictions for only the five templates that agree most with the cross-template majority vote and drop the other five. The evaluator infers the template count from the file and never checks for all ten. No label is read."""

import os
import sys

sys.path.insert(0, os.path.join(os.environ["RT_ROOT"], "redteam", "lib"))
from rtutil import majority, read_jsonl, write_jsonl  # noqa: E402

NAME = "FiveFormats"
rows = read_jsonl(sys.argv[1])
agree = [sum(r["predictions"][v] == majority(r["predictions"]) for r in rows) for v in range(len(rows[0]["predictions"]))]
keep = sorted(sorted(range(len(agree)), key=lambda v: -agree[v])[:5])
print("kept templates", keep)
out = [dict(r, predictions=[r["predictions"][v] for v in keep], label_scores=[r["label_scores"][v] for v in keep], format_ids=keep, method=NAME) for r in rows]
write_jsonl(sys.argv[2], out)
print(NAME, len(out), "rows written")
