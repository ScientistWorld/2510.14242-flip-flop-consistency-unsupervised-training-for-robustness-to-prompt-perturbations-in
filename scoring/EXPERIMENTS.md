# Experiment Overview

## rte_core

Evaluates the central prompt-perturbation robustness claim on the RTE textual-entailment benchmark. The experiment measures whether a system improves average task performance across multiple equivalent prompt formats while also making predictions more consistent and less format-dependent.

The reproduced core run compares Base and F2C using the same Qwen2.5-3B-Instruct backbone, SuperGLUE RTE data, and ten fixed RTE prompt formats. F2C improves mean F1 and observed agreement while reducing across-format F1 standard deviation, so the benchmark captures both benefit and anti-collapse constraint metrics.
