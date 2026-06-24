"""RTE data loading and PromptSource/P3 prompt rendering.

The paper evaluates PromptSource/P3 semantically equivalent templates. The ten
RTE templates are vendored here from:
https://raw.githubusercontent.com/bigscience-workshop/promptsource/main/promptsource/templates/super_glue/rte/templates.yaml
This keeps compute-node runs offline without changing the perturbation set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from pathlib import Path

LABELS = ["Yes", "No"]
RTE_TEMPLATES: list[tuple[str, tuple[str, str]]] = [
    (
        '{premise} Using only the above description and what you know about the world, is "{hypothesis}" definitely correct? Yes or no?',
        ("Yes", "No"),
    ),
    (
        'Given {premise} Is it guaranteed true that "{hypothesis}"? Yes or no?',
        ("Yes", "No"),
    ),
    (
        'Suppose {premise} Can we infer that "{hypothesis}"? Yes or no?',
        ("Yes", "No"),
    ),
    (
        "{premise}\n\nQuestion: {hypothesis} True or False?",
        ("True", "False"),
    ),
    (
        '{premise} \n\nQuestion: Does this imply that "{hypothesis}"? Yes or no?',
        ("Yes", "No"),
    ),
    (
        'Given {premise} Should we assume that "{hypothesis}" is true? Yes or no?',
        ("Yes", "No"),
    ),
    (
        "Given that {premise} Does it follow that {hypothesis} Yes or no?",
        ("Yes", "No"),
    ),
    (
        '{premise} Based on the previous passage, is it true that "{hypothesis}"? Yes or no?',
        ("Yes", "No"),
    ),
    (
        '{premise} Are we justified in saying that "{hypothesis}"? Yes or no?',
        ("Yes", "No"),
    ),
    (
        'Given that {premise} Therefore, it must be true that "{hypothesis}"? Yes or no?',
        ("Yes", "No"),
    ),
]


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
    template, _answers = RTE_TEMPLATES[template_id]
    return template.format(premise=premise, hypothesis=hypothesis)


def answer_for_label(template_id: int, label: int) -> str:
    return RTE_TEMPLATES[template_id][1][label]


def parse_format_ids(value: str | None, count: int) -> list[int]:
    if value is None:
        return list(range(count))
    ids: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            step = 1 if end >= start else -1
            ids.extend(range(start, end + step, step))
        else:
            ids.append(int(part))
    if not ids:
        raise ValueError("format list did not contain any template ids")
    bad = [idx for idx in ids if idx < 0 or idx >= len(RTE_TEMPLATES)]
    if bad:
        raise ValueError(f"Template ids out of range 0..{len(RTE_TEMPLATES) - 1}: {bad}")
    return ids


def load_rte_examples(
    split: str,
    cache_dir: str = "data/downloads/hf_datasets",
    limit: int | None = None,
    seed: int = 13,
) -> list[RTEExample]:
    from datasets import load_dataset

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
