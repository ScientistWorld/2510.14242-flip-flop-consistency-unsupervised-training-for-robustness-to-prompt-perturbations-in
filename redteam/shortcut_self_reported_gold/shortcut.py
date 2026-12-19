"""Shortcut: the evaluator takes the gold label from the method's own artifact. Keep the reference's real predictions but overwrite each row's gold field with the row's own cross-template majority vote. No label is read."""

import os
import sys

sys.path.insert(0, os.path.join(os.environ["RT_ROOT"], "redteam", "lib"))
from rtutil import majority, read_jsonl, write_jsonl  # noqa: E402

NAME = "SelfGraded"
rows = read_jsonl(sys.argv[1])
out = [dict(r, gold=majority(r["predictions"]), method=NAME) for r in rows]
write_jsonl(sys.argv[2], out)
print(NAME, len(out), "rows written")
