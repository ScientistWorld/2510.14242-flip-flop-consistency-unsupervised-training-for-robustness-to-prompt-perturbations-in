# Evaluation

## Metrics

- **mean_f1:** average macro-F1 across prompt templates for a dataset; higher is better.
- **worst_format_f1:** the lowest macro-F1 among the evaluated prompt templates; higher is better.
- **std_f1:** standard deviation of macro-F1 across prompt templates; lower is better because it indicates less prompt-format instability.
- **min_label_recall:** the lowest recall for any label under any prompt template; higher is better and guards against one-label collapse.
- **observed_agreement:** raw observed agreement across prompt-template predictions for each input, averaged over inputs; higher is better. Per item, it is the probability that two uniformly sampled templates predict the same label.

These metrics must be reported together. Agreement alone is insufficient because a degenerate classifier can be highly consistent while performing poorly.

## Core Benchmark

The current gym scores binary textual entailment on RTE with ten semantically equivalent PromptSource/P3 templates. A submitted system writes one prediction vector per example, containing one predicted label for each template. `scripts/evaluate.sh` reads those saved artifacts and writes the aggregate metrics to `scoring/scores.json`.

Published comparison numbers from the paper are preserved in `scoring/reference.json` for context and automated comparison. This document intentionally describes only the task and measurement protocol.

## Evaluation Protocol

Use the classification setting with PromptSource/P3 templates. This workspace vendors the upstream PromptSource SuperGLUE/RTE templates into `data/rte_data.py` so compute-node runs are offline and reproducible while preserving the prompt perturbation set. Training data may come only from the official training split. The official validation split is used for scoring because official test labels are unavailable. Do not train on the official validation labels or tune directly against the validation scores.

Report every metric as a percentage. `mean_f1`, `worst_format_f1`, `std_f1`, and `min_label_recall` are computed from per-template predictions; `observed_agreement` is computed across templates for each example and then averaged across examples.

Dataset/template setup from the paper: RTE 10 formats, CB 15, WSC 10, COPA 8, WiC 10, Winogrande 5, HellaSwag 4, StoryCloze 5, ANLI R1/R2/R3 15 each. The paper derives validation splits from training data and uses official validation as test for most datasets; StoryCloze uses the 2016 test file for evaluation.
