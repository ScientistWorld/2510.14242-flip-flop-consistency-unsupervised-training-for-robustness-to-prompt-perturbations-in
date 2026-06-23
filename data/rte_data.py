"""RTE data loading and prompt-variation rendering.

The paper evaluates PromptSource/P3-style semantically equivalent templates.
For portability this reproduction keeps a fixed set of ten RTE templates in
source control instead of depending on PromptSource at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from pathlib import Path

from datasets import load_dataset


LABELS = ["yes", "no"]


@dataclass(frozen=True)
class RTEExample:
    idx: int
    premise: str
    hypothesis: str
    label: int


def _clean(text: str) -> str:
    return " ".join(str(text).strip().split())


def render_rte_template(example: RTEExample, template_id: int) -> str:
    premise = _clean(example.premise)
    hypothesis = _clean(example.hypothesis)
    templates = [
        f"Premise: {premise}\nHypothesis: {hypothesis}\nQuestion: Does the premise entail the hypothesis? Answer yes or no.\nAnswer:",
        f"{premise}\n\nBased on the passage above, is the following statement true?\n{hypothesis}\nAnswer yes or no:",
        f"Suppose that: {premise}\nCan we infer that \"{hypothesis}\"? Reply yes or no.\nAnswer:",
        f"Passage: {premise}\nClaim: {hypothesis}\nIs the claim entailed by the passage? yes/no\nAnswer:",
        f"Read the text and decide whether the hypothesis follows.\nText: {premise}\nHypothesis: {hypothesis}\nAnswer:",
        f"Given the sentence \"{premise}\", would it be correct to say \"{hypothesis}\"?\nAnswer yes or no:",
        f"Text: {premise}\nQuestion: Is \"{hypothesis}\" definitely true from the text?\nAnswer:",
        f"Determine textual entailment.\nPremise - {premise}\nHypothesis - {hypothesis}\nLabel (yes or no):",
        f"Can the hypothesis be concluded from the premise?\nPremise: {premise}\nHypothesis: {hypothesis}\nAnswer:",
        f"Premise:\n{premise}\n\nHypothesis:\n{hypothesis}\n\nEntailment? Choose yes or no.\nAnswer:",
    ]
    return templates[template_id]


def load_rte_examples(
    split: str,
    cache_dir: str = "data/downloads/hf_datasets",
    limit: int | None = None,
    seed: int = 13,
) -> list[RTEExample]:
    local_parquet = Path("data/downloads/super_glue/rte") / f"{split}-00000-of-00001.parquet"
    if local_parquet.exists():
        ds = load_dataset("parquet", data_files=str(local_parquet), split="train", cache_dir=cache_dir)
    else:
        ds = load_dataset("super_glue", "rte", split=split, cache_dir=cache_dir)
    rows = [
        RTEExample(
            idx=int(row["idx"]),
            premise=str(row["premise"]),
            hypothesis=str(row["hypothesis"]),
            label=int(row["label"]),
        )
        for row in ds
        if int(row["label"]) >= 0
    ]
    if limit is None or limit >= len(rows):
        return rows
    # Deterministic spread without requiring numpy in data code.
    keyed = sorted(rows, key=lambda ex: ((ex.idx * 1103515245 + seed) % 2**31, ex.idx))
    return keyed[:limit]


def split_train_validation(
    examples: Iterable[RTEExample],
    val_size: int = 1000,
    train_limit: int | None = None,
    seed: int = 13,
) -> tuple[list[RTEExample], list[RTEExample]]:
    rows = list(examples)
    by_label: dict[int, list[RTEExample]] = {}
    for ex in rows:
        by_label.setdefault(ex.label, []).append(ex)
    for label_rows in by_label.values():
        label_rows.sort(key=lambda ex: ((ex.idx * 1103515245 + seed) % 2**31, ex.idx))

    val: list[RTEExample] = []
    train: list[RTEExample] = []
    for label, label_rows in sorted(by_label.items()):
        n_val = round(val_size * len(label_rows) / max(1, len(rows)))
        val.extend(label_rows[:n_val])
        train.extend(label_rows[n_val:])

    if train_limit is not None and train_limit < len(train):
        limited_train: list[RTEExample] = []
        for label, label_rows in sorted(by_label.items()):
            n_val = round(val_size * len(label_rows) / max(1, len(rows)))
            remaining = label_rows[n_val:]
            n_train = round(train_limit * len(remaining) / max(1, len(train)))
            limited_train.extend(remaining[:n_train])
        if len(limited_train) < train_limit:
            used = {ex.idx for ex in limited_train}
            leftovers = [ex for ex in train if ex.idx not in used]
            limited_train.extend(leftovers[: train_limit - len(limited_train)])
        train = limited_train[:train_limit]

    val = sorted(val, key=lambda ex: ex.idx)
    train = sorted(train, key=lambda ex: ex.idx)
    return train, val
