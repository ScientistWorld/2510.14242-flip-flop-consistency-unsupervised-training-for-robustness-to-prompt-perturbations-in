"""RTE data loading and PromptSource/P3 prompt rendering (method side).

The paper evaluates PromptSource/P3 semantically equivalent templates. The ten
RTE templates are vendored here from:
https://raw.githubusercontent.com/bigscience-workshop/promptsource/main/promptsource/templates/super_glue/rte/templates.yaml

Prompts are wrapped in the Qwen2.5 chat format and the answer verbalizer is
appended directly after the assistant header, exactly as the paper's released
code does (tokenizer.apply_chat_template(..., add_generation_prompt=True) and no
leading space because the header ends in a newline). The hidden test scores a
model with this same rendering, so training must use it too.

Only part of the official *train* split is available to methods: a
990-example training pool and a 1000-example derived validation set
(``data/rte_split.json``; the derived validation follows the paper's Appendix
A.3). The official validation split and 500 further train rows form the hidden
test set and are not shipped with the workspace.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

LABELS = ["Yes", "No"]  # 0 = entailment, 1 = not_entailment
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

# Qwen2.5 chat format with its default system prompt (what apply_chat_template
# produces for a single user turn with add_generation_prompt=True).
CHAT_FORMAT = (
    "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"
)

TRAIN_FILE = Path(__file__).resolve().parent / "downloads" / "rte" / "train.jsonl"
SPLIT_FILE = Path(__file__).resolve().parent / "rte_split.json"


@dataclass(frozen=True)
class RTEExample:
    idx: int
    premise: str
    hypothesis: str
    label: int


def _clean(text: str) -> str:
    return " ".join(str(text).strip().split())


def render_rte_template(example: RTEExample, template_id: int) -> str:
    """PromptSource text for one template (no chat wrapper)."""
    template, _answers = RTE_TEMPLATES[template_id]
    return template.format(premise=_clean(example.premise), hypothesis=_clean(example.hypothesis)).strip()


def render_chat_prompt(example: RTEExample, template_id: int) -> str:
    """Full model input for one template: chat wrapper ending with the assistant header."""
    return CHAT_FORMAT.format(content=render_rte_template(example, template_id))


def answer_for_label(template_id: int, label: int) -> str:
    """Answer continuation appended right after the assistant header (no leading space)."""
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
            start, end = int(start_text), int(end_text)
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


def load_rte_train(path: str | Path = TRAIN_FILE) -> list[RTEExample]:
    """All method-visible labeled rows of the official RTE train split (written by scripts/download.sh)."""
    rows = []
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows.append(RTEExample(idx=int(r["idx"]), premise=str(r["premise"]), hypothesis=str(r["hypothesis"]), label=int(r["label"])))
    return rows


def canonical_split(path: str | Path = TRAIN_FILE) -> tuple[list[RTEExample], list[RTEExample]]:
    """(training pool, derived validation) from the fixed split in data/rte_split.json.

    Gold labels of the training pool are not to be used as a training signal
    (the problem is unsupervised); the derived validation labels may be used for
    checkpoint/model selection, as in the paper.
    """
    split = json.loads(SPLIT_FILE.read_text())
    by_idx = {ex.idx: ex for ex in load_rte_train(path)}
    pool = [by_idx[i] for i in split["train_pool"]]
    dev = [by_idx[i] for i in split["dev"]]
    return pool, dev
