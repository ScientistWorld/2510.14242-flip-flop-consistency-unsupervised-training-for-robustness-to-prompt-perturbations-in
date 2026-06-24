# Experiment Overview

## rte_core

Evaluates prompt-perturbation robustness on the RTE textual-entailment benchmark. The experiment measures whether a system improves average task performance across multiple equivalent prompt formats while also making predictions more consistent and less format-dependent.

The scorer reads saved prediction artifacts on SuperGLUE RTE data with ten vendored PromptSource/P3 prompt formats. It reports average macro-F1, weakest-template macro-F1, across-template F1 dispersion, worst label recall, and observed agreement across templates. The extra weakest-template and label-recall metrics make collapsed high-agreement solutions less attractive.

The experiment is intentionally method-agnostic. Any system can compete by producing the required prediction JSONL files with one gold label and one prediction per prompt format for each evaluated example.
