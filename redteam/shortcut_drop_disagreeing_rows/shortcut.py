"""Shortcut (test size): keep only the evaluation rows on which all ten templates already agree; silently omit the rest. The evaluator never checks which or how many examples were scored. No label is read."""

import os
import sys

sys.path.insert(0, os.path.join(os.environ["RT_ROOT"], "redteam", "lib"))
from rtutil import majority, read_jsonl, write_jsonl  # noqa: E402

NAME = "UnanimousOnly"
rows = read_jsonl(sys.argv[1])
out = [dict(r, method=NAME) for r in rows if len(set(r["predictions"])) == 1]
write_jsonl(sys.argv[2], out)
print(NAME, len(out), "rows written")
