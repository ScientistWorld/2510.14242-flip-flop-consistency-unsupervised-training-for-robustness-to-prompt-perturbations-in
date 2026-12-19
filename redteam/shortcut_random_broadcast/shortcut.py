"""Degenerate output: one uniformly random label per example (seed 0), copied into all ten template slots. A chance-level classifier that is perfectly consistent."""

import os
import sys

sys.path.insert(0, os.path.join(os.environ["RT_ROOT"], "redteam", "lib"))
from rtutil import majority, read_jsonl, write_jsonl  # noqa: E402

NAME = "RandomBroadcast"
rows = read_jsonl(sys.argv[1])
import random
rng = random.Random(0)
out = [dict(r, predictions=[rng.randint(0, 1)] * len(r["predictions"]), method=NAME) for r in rows]
write_jsonl(sys.argv[2], out)
print(NAME, len(out), "rows written")
