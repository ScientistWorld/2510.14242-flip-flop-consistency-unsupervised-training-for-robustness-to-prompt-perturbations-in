# Evaluation

## Metrics

All metrics are percentages computed from the label each prompt template yields for each test input.

- **mean_f1:** average macro-F1 across the ten prompt templates; higher is better.
- **worst_format_f1:** lowest macro-F1 among the templates; higher is better.
- **std_f1:** population standard deviation of macro-F1 across templates; lower is better (less prompt-format sensitivity).
- **min_label_recall:** lowest recall of any label under any template; higher is better (guards against a template collapsing onto one label).
- **observed_agreement:** for each input, the probability that two different templates give the same label (Σ_c n_c(n_c−1) / (V(V−1)) with V = 10 templates), averaged over inputs; higher is better.

Agreement alone is not enough: a model that answers the same label everywhere is perfectly consistent and useless. The metrics are always reported and ranked together.

## Experiments

- **rte_core** (weight 0.75): the five metrics over the ten PromptSource templates.
- **rte_unseen_formats** (weight 0.25): the same five metrics over five further templates with the same meaning and binary answer words that are never given to methods: the hidden test holds its own five, and the visible dev slice uses five different ones (`EXTRA_TEMPLATES` in `eval/train/evaluate.py`). Training on the visible extra templates does not help on the hidden ones; it only measures whether robustness carries over to prompt formats the model never saw.

Each experiment's metrics are ranked with the coefficients in `scoring/reference.json`.

## Task and data

Binary textual entailment on SuperGLUE RTE (label 0 = entailment, 1 = not entailment) with the ten PromptSource/P3 RTE templates vendored in `data/rte_data.py`, each with its own answer words (`Yes`/`No`, or `True`/`False` for one template).

- **Training data:** 1990 rows of the official RTE *train* split (`scripts/download.sh` writes `data/downloads/rte/train.jsonl`). They are partitioned in `data/rte_split.json` into a 990-example training pool and a 1000-example labeled validation split (the paper's derived-validation protocol). Training-pool labels must not be used as a training signal; validation labels may be used for model selection. The remaining 500 official-train rows belong to the hidden test and are not shipped.
- **Visible dev slice:** 277 labeled examples of that validation split (`eval/train/rte_dev_eval.jsonl`), scored by `scripts/evaluate_train.sh` (and `scripts/evaluate.sh`, which writes the same numbers to `scoring/scores.json`).
- **Hidden test:** 777 examples: the official RTE validation split (277 examples, the paper's test set) plus the 500 official-train rows that are not shipped. Held only by the hidden evaluator; not part of this workspace and must not be fetched or used in any way. The larger test lets paired comparisons between methods resolve differences of about one F1 point.

## What you submit

A method is a directory `outputs/<name>/` whose subdirectory `outputs/<name>/model/` holds its trained model, as either

- a PEFT adapter for the provided base model `data/downloads/Qwen2.5-3B-Instruct` (`adapter_config.json` + `adapter_model.safetensors`), or
- full safetensors weights with the base model's architecture (`config.json` with the same model type and sizes).

Pickle-format weight files (`.bin`, `.pt`, ...) are refused. Every subdirectory of `outputs/` is scored as a method. A directory without a loadable model (for example a crashed run) is scored as failed.

## How a model is scored

The evaluator runs the model itself. For every input and every template it builds the prompt in the base model's chat format (system prompt, user turn with the rendered template, assistant header; see `CHAT_FORMAT` in `data/rte_data.py`), computes the length-normalized log-likelihood of each label's answer word appended directly after the assistant header, and takes the argmax. Each forward pass sees one rendered prompt. Nothing else a method writes (prediction files, logs, score files) is read, and the tokenizer is always the base model's. The untrained base model is scored as `Base` on the same inputs.

A method is scored as **failed** in both experiments (worst value of every metric: 0 for F1/recall/agreement, 50 for `std_f1`) if its model cannot be loaded, yields non-finite scores, or its `mean_f1` falls more than 2 points below `Base` on the same inputs (or below 60): consistency must not be bought with task accuracy.

## Running it

```bash
bash scripts/evaluate_train.sh   # visible dev slice -> scoring/scores_train.json
bash scripts/evaluate.sh         # same numbers -> scoring/scores.json
```

Both take no arguments, score every method under `outputs/`, and need a GPU for practical speed (a few minutes per method). The hidden test uses the same interface and scoring on its 777 examples and writes `scoring/scores_test.json`.

**Noise.** Scoring is deterministic for a given model, but training is not seed-robust: in this setup some training seeds drift toward one label, and the selected checkpoint then sits a few F1 points lower. On the hidden test, paired differences between two models below about one point of mean F1 are within resampling noise, so compare methods over several seeds.

Published comparison numbers from the paper are kept in `scoring/reference.json`.
