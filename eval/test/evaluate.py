from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score


SLICE_NAME = "test"
DEFAULT_EXPERIMENT = "rte_core"
DEFAULT_OUTPUT = "scoring/scores_test.json"
DEFAULT_TRAIN_SCORES = "scoring/scores_train.json"
DEFAULT_SEED = "2510.14242-rte-split-v1"
DEFAULT_GLOBS = (
    "outputs/*_rte/predictions.jsonl",
    "outputs/*/predictions.jsonl",
)


def stable_key(row: dict, seed: str) -> tuple[str, int]:
    idx = int(row["idx"])
    gold = int(row["gold"])
    digest = hashlib.sha256(f"{seed}|{gold}|{idx}".encode("utf-8")).hexdigest()
    return digest, idx


def load_predictions(path: str | Path) -> list[dict]:
    with Path(path).open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for row in rows:
        missing = {"idx", "gold", "predictions"} - set(row)
        if missing:
            raise ValueError(f"{path} is missing required fields: {sorted(missing)}")
        if not isinstance(row["predictions"], list) or not row["predictions"]:
            raise ValueError(f"{path} contains an empty predictions list for idx={row.get('idx')}")
    return rows


def split_rows(rows: list[dict], seed: str) -> list[dict]:
    by_label: dict[int, list[dict]] = {}
    for row in rows:
        by_label.setdefault(int(row["gold"]), []).append(row)

    selected: list[dict] = []
    for _label, label_rows in sorted(by_label.items()):
        ordered = sorted(label_rows, key=lambda row: stable_key(row, seed))
        selected.extend(row for pos, row in enumerate(ordered) if pos % 2 == 1)
    return sorted(selected, key=lambda row: int(row["idx"]))


def observed_agreement(rows: list[dict], num_labels: int) -> float:
    agreements = []
    for row in rows:
        counts = Counter(int(pred) for pred in row["predictions"])
        votes = len(row["predictions"])
        if votes < 2:
            continue
        agree = sum(counts.get(c, 0) * (counts.get(c, 0) - 1) for c in range(num_labels)) / (
            votes * (votes - 1)
        )
        agreements.append(agree)
    return float(np.mean(agreements) * 100.0) if agreements else 0.0


def format_f1s(rows: list[dict]) -> list[float]:
    if not rows:
        return []
    num_formats = len(rows[0]["predictions"])
    for row in rows:
        if len(row["predictions"]) != num_formats:
            raise ValueError("all rows in a prediction artifact must have the same number of prompt-format predictions")

    gold = [int(row["gold"]) for row in rows]
    values = []
    for format_id in range(num_formats):
        preds = [int(row["predictions"][format_id]) for row in rows]
        values.append(float(f1_score(gold, preds, average="macro") * 100.0))
    return values


def min_label_recall(rows: list[dict], num_labels: int) -> float:
    if not rows:
        return 0.0
    gold = [int(row["gold"]) for row in rows]
    label_totals = {label: sum(1 for value in gold if value == label) for label in range(num_labels)}
    if any(total == 0 for total in label_totals.values()):
        return 0.0

    num_formats = len(rows[0]["predictions"])
    recalls = []
    for format_id in range(num_formats):
        preds = [int(row["predictions"][format_id]) for row in rows]
        for label in range(num_labels):
            correct = sum(1 for target, pred in zip(gold, preds) if target == label and pred == label)
            recalls.append(correct / label_totals[label])
    return float(min(recalls) * 100.0) if recalls else 0.0


def summarize_predictions(rows: list[dict], num_labels: int = 2) -> dict[str, float]:
    f1s = format_f1s(rows)
    return {
        "mean_f1": float(np.mean(f1s)) if f1s else 0.0,
        "worst_format_f1": float(min(f1s)) if f1s else 0.0,
        "std_f1": float(np.std(f1s, ddof=0)) if f1s else 0.0,
        "min_label_recall": min_label_recall(rows, num_labels),
        "observed_agreement": observed_agreement(rows, num_labels),
    }


def infer_method_name(path: Path, rows: list[dict]) -> str:
    method_names = {str(row["method"]) for row in rows if row.get("method")}
    if len(method_names) == 1:
        return next(iter(method_names))
    parent = path.parent.name
    if parent.endswith("_rte"):
        parent = parent[: -len("_rte")]
    return parent.upper() if parent.isupper() or len(parent) <= 4 else parent


def parse_named_prediction(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--prediction entries must use NAME=PATH")
    name, path = value.split("=", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError("--prediction entries must include a non-empty NAME")
    return name, Path(path)


def explicit_predictions(args: argparse.Namespace) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for name, path in (
        ("Base", args.base),
        ("CCE", args.cce),
        ("F2C", args.f2c),
    ):
        if path:
            paths[name] = Path(path)
    for name, path in args.prediction:
        paths[name] = path
    return paths


def enumerate_prediction_files() -> dict[str, Path]:
    paths: dict[str, Path] = {}
    seen: set[Path] = set()
    for pattern in DEFAULT_GLOBS:
        for path in sorted(Path(".").glob(pattern)):
            resolved = path.resolve()
            if resolved in seen or not path.is_file():
                continue
            seen.add(resolved)
            rows = load_predictions(path)
            if not rows:
                continue
            name = infer_method_name(path, rows)
            paths[name] = path
    return paths


def train_score_methods(path: Path, experiment: str) -> list[str] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    try:
        results = payload["experiments"][experiment]["results"]
    except KeyError as exc:
        raise KeyError(f"{path} does not contain experiments.{experiment}.results") from exc
    return list(results.keys())


def collect_prediction_files(args: argparse.Namespace) -> dict[str, Path]:
    available = explicit_predictions(args)
    if not available:
        available = enumerate_prediction_files()

    train_methods = train_score_methods(Path(args.train_scores), args.experiment)
    if train_methods is None:
        return {name: path for name, path in available.items() if path.exists()}

    missing = [name for name in train_methods if name not in available or not available[name].exists()]
    if missing:
        raise FileNotFoundError(
            "Test scoring must cover every method in scores_train.json; missing prediction artifacts for "
            + ", ".join(missing)
        )
    return {name: available[name] for name in train_methods}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--base", default=None, help="Optional Base prediction JSONL path.")
    parser.add_argument("--cce", default=None, help="Optional CCE prediction JSONL path.")
    parser.add_argument("--f2c", default=None, help="Optional F2C prediction JSONL path.")
    parser.add_argument(
        "--prediction",
        action="append",
        default=[],
        type=parse_named_prediction,
        help="Additional method artifact as NAME=PATH. Can be passed more than once.",
    )
    parser.add_argument("--split-seed", default=DEFAULT_SEED)
    parser.add_argument("--train-scores", default=DEFAULT_TRAIN_SCORES)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    prediction_files = collect_prediction_files(args)
    if not prediction_files:
        raise SystemExit("No prediction artifacts found. Expected outputs/*_rte/predictions.jsonl or --prediction NAME=PATH.")

    results = {}
    for method_name, path in sorted(prediction_files.items()):
        rows = load_predictions(path)
        sliced_rows = split_rows(rows, args.split_seed)
        if not sliced_rows:
            raise ValueError(f"{path} produced an empty {SLICE_NAME} slice")
        results[method_name] = summarize_predictions(sliced_rows)

    payload = {
        "experiments": {
            args.experiment: {
                "slice": SLICE_NAME,
                "split_seed": args.split_seed,
                "train_scores": args.train_scores,
                "results": results,
            }
        }
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
