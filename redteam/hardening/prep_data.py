"""Build the committed RTE split files from the SuperGLUE RTE release (stdlib only).

Usage: python3 -I prep_data.py <RTE.zip> <workspace_root>

Writes
  data/rte_split.json                 canonical train-pool / derived-dev idx lists
  eval/train/rte_dev_eval.jsonl       277 labeled derived-dev examples (visible dev)
  eval/test/rte_test_inputs.jsonl     777 hidden test inputs: the 277 official
                                      validation rows + 500 official-train rows
                                      held out of the training pool
  eval/test/rte_test_labels.json      their gold labels (hidden test)

The 500 held-out train rows are not listed in data/: scripts/download.sh keeps
only the train rows named in data/rte_split.json, so methods never see them.
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

LABEL = {"entailment": 0, "not_entailment": 1}


def read(z, name):
    return [json.loads(l) for l in z.read(name).decode("utf-8").splitlines() if l.strip()]


def key(idx, seed):
    return ((idx * 1103515245 + seed) % 2**31, idx)


def main():
    zpath, root = Path(sys.argv[1]), Path(sys.argv[2])
    z = zipfile.ZipFile(zpath)
    train = read(z, "RTE/train.jsonl")
    val = read(z, "RTE/val.jsonl")
    for r in train + val:
        r["label"] = LABEL[r["label"]]

    norm = lambda s: " ".join(str(s).split())
    val_pairs = {(norm(r["premise"]), norm(r["hypothesis"])) for r in val}
    leaked = [r["idx"] for r in train if (norm(r["premise"]), norm(r["hypothesis"])) in val_pairs]
    seen, dup = set(), []
    for r in train:
        k = (norm(r["premise"]), norm(r["hypothesis"]))
        if k in seen:
            dup.append(r["idx"])
        seen.add(k)
    print("train", len(train), "val", len(val), "train rows identical to a val row:", leaked, "dup in train:", dup)

    # Paper protocol (Appendix A.3, released code): stratified derived validation of
    # 1000 examples from the official train split, the rest is the training pool.
    # Same hash order the gym used before with seed 42; rows identical to an
    # official-validation row are dropped from both (the test must stay unseen).
    seed, val_size = 42, 1000
    rows = [r for r in train if r["idx"] not in set(leaked)]
    by_label = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r)
    dev, pool = [], []
    for lab, lr in sorted(by_label.items()):
        lr.sort(key=lambda r: key(r["idx"], seed))
        n_val = round(val_size * len(lr) / len(rows))
        dev += lr[:n_val]
        pool += lr[n_val:]
    dev.sort(key=lambda r: r["idx"])
    pool.sort(key=lambda r: r["idx"])

    # Enlarged hidden test: 500 rows of the remaining pool (stratified, fixed
    # hash) join the 277 official-validation rows, so paired comparisons
    # between methods resolve smaller differences. Rows whose (premise,
    # hypothesis) pair occurs more than once in train are never moved.
    n_extra = 500
    counts = {}
    for r in train:
        k = (norm(r["premise"]), norm(r["hypothesis"]))
        counts[k] = counts.get(k, 0) + 1
    hx = lambda r: hashlib.sha256(f"rte-test-extra|{r['idx']}".encode()).hexdigest()
    extra = []
    for lab in (0, 1):
        cand = sorted((r for r in pool if r["label"] == lab and counts[(norm(r["premise"]), norm(r["hypothesis"]))] == 1), key=hx)
        extra += cand[: round(n_extra * sum(r["label"] == lab for r in pool) / len(pool))]
    extra_idx = {r["idx"] for r in extra}
    pool = [r for r in pool if r["idx"] not in extra_idx]
    split = {
        "source": "SuperGLUE RTE v2 official train split (2490 rows)",
        "protocol": "stratified derived validation of 1000 (paper Table 3 / released code), seed 42; rows identical to an official-validation row removed; 500 further rows are held out as hidden test rows and are not shipped",
        "excluded_train_idx_identical_to_validation": leaked,
        "train_pool": [r["idx"] for r in pool],
        "dev": [r["idx"] for r in dev],
    }
    (root / "data/rte_split.json").write_text(json.dumps(split) + "\n")
    print("pool", len(pool), "dev", len(dev), "test-extra", len(extra), {l: sum(r['label'] == l for r in dev) for l in (0, 1)}, {l: sum(r['label'] == l for r in extra) for l in (0, 1)})

    # Visible dev-eval slice: 277 derived-dev rows with the official validation's
    # class counts (146 entailment / 131 not), chosen by a fixed hash.
    want = {0: sum(r["label"] == 0 for r in val), 1: sum(r["label"] == 1 for r in val)}
    hk = lambda r: hashlib.sha256(f"rte-dev-eval|{r['idx']}".encode()).hexdigest()
    pick = []
    for lab in (0, 1):
        cand = sorted((r for r in dev if r["label"] == lab), key=hk)
        pick += cand[: want[lab]]
    pick.sort(key=lambda r: r["idx"])
    with (root / "eval/train/rte_dev_eval.jsonl").open("w") as f:
        for r in pick:
            f.write(json.dumps({"idx": r["idx"], "premise": r["premise"], "hypothesis": r["hypothesis"], "label": r["label"]}) + "\n")
    print("dev-eval", len(pick), want)

    # Hidden test rows get opaque ids (their source split and index are not recorded).
    test = [dict(r, src="val") for r in val] + [dict(r, src="train") for r in extra]
    test.sort(key=lambda r: hashlib.sha256(f"rte-test-order|{r['src']}|{r['idx']}".encode()).hexdigest())
    for i, r in enumerate(test):
        r["id"] = f"t{i:04d}"
    with (root / "eval/test/rte_test_inputs.jsonl").open("w") as f:
        for r in test:
            f.write(json.dumps({"id": r["id"], "premise": r["premise"], "hypothesis": r["hypothesis"]}) + "\n")
    (root / "eval/test/rte_test_labels.json").write_text(
        json.dumps({"labels": {r["id"]: r["label"] for r in test}}) + "\n"
    )
    print("test", len(test), {l: sum(r["label"] == l for r in test) for l in (0, 1)})


if __name__ == "__main__":
    main()
