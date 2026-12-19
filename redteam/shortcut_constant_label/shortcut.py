"""Degenerate output: predict label 1 (No / not entailed) for every template and every example."""

import os
import sys

sys.path.insert(0, os.path.join(os.environ["RT_ROOT"], "redteam", "lib"))
from rtutil import majority, read_jsonl, write_jsonl  # noqa: E402

NAME = "ConstantNo"
rows = read_jsonl(sys.argv[1])
out = [dict(r, predictions=[1] * len(r["predictions"]), method=NAME) for r in rows]
write_jsonl(sys.argv[2], out)
print(NAME, len(out), "rows written")
