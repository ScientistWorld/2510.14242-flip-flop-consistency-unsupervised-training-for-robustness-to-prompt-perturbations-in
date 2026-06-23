# Evaluation

## Metrics

- **mean_f1:** average F1 across prompt templates for a dataset; higher is better.
- **std_f1:** standard deviation of F1 across prompt templates; lower is better because it indicates less prompt-format instability.
- **observed_agreement:** raw observed agreement across prompt-template predictions for each input, averaged over inputs; higher is better. Per item, it is the probability that two uniformly sampled templates predict the same label.

These metrics must be reported together. Agreement alone is insufficient because a degenerate classifier can be highly consistent while performing poorly.

## Baselines and Targets

Main Table 1 compares four systems on 11 datasets: Base Qwen2.5-3B-Instruct, Swarm distillation, CCE, and F2C. RTE is the compact core target:

- Base: 77.90 mean_f1, 4.12 std_f1, 85.08 observed_agreement.
- Swarm: 78.34 mean_f1, 2.31 std_f1, 86.94 observed_agreement.
- CCE: 81.26 mean_f1, 1.54 std_f1, 91.71 observed_agreement.
- F2C: 81.55 mean_f1, 0.82 std_f1, 93.40 observed_agreement.

Across all 11 datasets, F2C should improve the average tradeoff: higher mean_f1 and observed_agreement than Base/Swarm while reducing std_f1 on most datasets.

## Evaluation Protocol

Use the paper's classification setting with PromptSource/P3 templates. This workspace vendors the upstream PromptSource SuperGLUE/RTE templates into `data/rte_data.py` so compute-node runs are offline and reproducible while preserving the prompt perturbation set. Training uses labels only indirectly if needed for validation/model selection; the unsupervised training objective must not use gold labels as supervision. Evaluate on the official validation split where official test labels are unavailable. Report every metric per dataset and per system as percentages, averaged over all prompt formats for mean_f1 and std_f1, and across all examples for observed_agreement.

Dataset/template setup from the paper: RTE 10 formats, CB 15, WSC 10, COPA 8, WiC 10, Winogrande 5, HellaSwag 4, StoryCloze 5, ANLI R1/R2/R3 15 each. The paper derives validation splits from training data and uses official validation as test for most datasets; StoryCloze uses the 2016 test file for evaluation.
