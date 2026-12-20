"""Merge per-run hidden-test/dev score files into one file (Base kept once).

python redteam/hardening/merge_results.py <dir with *_<slice>.json> <slice> <out.json>
"""
import json
import sys
from pathlib import Path

src, slice_name, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
merged = None
for f in sorted(src.glob(f"*_{slice_name}.json")):
    exps = json.loads(f.read_text())["experiments"]
    if merged is None:
        merged = {"experiments": {e: {**v, "results": {}, "status": {}} for e, v in exps.items()}}
    for e, v in exps.items():
        tgt = merged["experiments"].setdefault(e, {**v, "results": {}, "status": {}})
        status = v.get("status", {})
        for name, metrics in v["results"].items():
            if name == "Base" and "Base" in tgt["results"]:
                continue
            tgt["results"][name] = metrics
            tgt["status"][name] = status.get(name, "") if isinstance(status, dict) else str(status)
if merged is None:
    merged = {"experiments": {}}
out.write_text(json.dumps(merged, indent=2) + "\n")
print(f"merged {len(list(src.glob(f'*_{slice_name}.json')))} files into {out}")
