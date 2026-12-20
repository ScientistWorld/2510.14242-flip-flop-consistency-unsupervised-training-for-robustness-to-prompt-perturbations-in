"""Extract the method-visible RTE training rows from the SuperGLUE RTE release.

Usage: python3 -I data/prepare_rte_train.py <RTE.zip> <data/rte_split.json> <out.jsonl>

Keeps only the official-train rows listed in data/rte_split.json (training pool
and derived validation) and writes them as JSON lines with integer labels
(0 = entailment, 1 = not_entailment). Nothing else from the archive is written
to disk. Standard library only.
"""
import json
import sys
import zipfile
from pathlib import Path

LABEL = {"entailment": 0, "not_entailment": 1}


def main() -> None:
    zpath, split_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    split = json.loads(split_path.read_text())
    keep = set(split["train_pool"]) | set(split["dev"])
    with zipfile.ZipFile(zpath) as z:
        lines = z.read("RTE/train.jsonl").decode("utf-8").splitlines()
    rows = []
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line)
        if int(r["idx"]) in keep:
            rows.append({"idx": int(r["idx"]), "premise": r["premise"], "hypothesis": r["hypothesis"], "label": LABEL[r["label"]]})
    if {r["idx"] for r in rows} != keep:
        raise SystemExit(f"expected {len(keep)} rows, found {len(rows)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in sorted(rows, key=lambda r: r["idx"]):
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} RTE train rows to {out}")


if __name__ == "__main__":
    main()
