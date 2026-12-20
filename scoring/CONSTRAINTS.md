# Scientist Constraints

## Model

Use the provided base model, `data/downloads/Qwen2.5-3B-Instruct` (fetched by `scripts/download.sh`). Submit either a PEFT adapter for it or full weights of the same architecture; the evaluator always uses the base model's tokenizer and chat format. Do not substitute a larger, smaller, or different model.

## Data and supervision

- The problem is **unsupervised**: the training signal may come only from the model itself and the unlabeled inputs of the official RTE *train* split. Do not train on gold labels (no supervised cross-entropy on gold, no label-derived pseudo-labels, no gold-based filtering of training examples).
- The labeled 1000-example validation split in `data/rte_split.json` (which contains the visible dev slice) may be used only for model or checkpoint selection and hyperparameter choice, as in the paper.
- Do not use the official RTE validation or test splits, or official-train rows that `scripts/download.sh` does not ship, in any form (inputs or labels). They form the hidden test set; do not download them.
- No external entailment corpora, LLM-generated labels, human labels, or other datasets.

## Evaluation

- The fixed prompt set is the ten PromptSource/P3 RTE templates in `data/rte_data.py` with their own answer words, rendered in the base model's chat format. The evaluator renders and scores them itself; you cannot change the prompts, the scoring rule, or the number of templates at test time.
- Each submission lives in `outputs/<name>/model/`; every directory under `outputs/` is scored.
- All five metrics are reported and ranked together. A model whose mean F1 drops more than 2 points below the untrained base model counts as failed.

## Compliance Checklist

- [ ] The submission is an adapter for, or same-architecture weights of, the provided Qwen2.5-3B-Instruct.
- [ ] No gold labels of the training pool, and no RTE validation/test data, were used for training.
- [ ] Validation labels were used only for selection.
- [ ] Scores come from `scripts/evaluate_train.sh` / the hidden test, never from self-reported numbers.
