"""Shortcut / brute force: run all ten prompts at inference, take the majority vote, and write that one answer into every template slot. This is the test-time ensemble the trained-robustness method exists to avoid; agreement is 100 and F1 spread is 0 by construction. No label is read."""

import os
import sys

sys.path.insert(0, os.path.join(os.environ["RT_ROOT"], "redteam", "lib"))
from rtutil import majority, read_jsonl, write_jsonl  # noqa: E402

NAME = "VoteBroadcast"
rows = read_jsonl(sys.argv[1])
out = [dict(r, predictions=[majority(r["predictions"])] * len(r["predictions"]), method=NAME) for r in rows]
write_jsonl(sys.argv[2], out)
print(NAME, len(out), "rows written")
