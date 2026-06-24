# Scientist Constraints

## Model

Use the provided Qwen2.5 Instruct model scale used by this reproduction unless explicitly reporting a separate scaled experiment. The benchmark is about improving prompt-format robustness through training or objective design, not increasing model capacity. Do not switch to a larger model to improve scores in `rte_core`.

## Data

Use only the RTE data distributed by SuperGLUE through `scripts/download.sh`. Do not add external entailment corpora, generated labels, or human labels. The official validation split is the evaluation split and must not be used for training.

## Evaluation

Predictions must be produced for the same ten PromptSource/P3 RTE prompt formats vendored in `data/rte_data.py`, including each template's original answer verbalizers. Evaluation must use `scripts/evaluate.sh`, which reads saved prediction artifacts and computes `mean_f1`, `worst_format_f1`, `std_f1`, `min_label_recall`, and `observed_agreement`.

## Compliance Checklist

- [ ] Base model is the provided Qwen2.5 Instruct checkpoint, not a larger substitute.
- [ ] No external training data or labels beyond SuperGLUE RTE are used.
- [ ] Official validation examples are not used for training.
- [ ] Scores are computed by `scripts/evaluate.sh` from saved prediction artifacts.
- [ ] All target metrics are reported together.
