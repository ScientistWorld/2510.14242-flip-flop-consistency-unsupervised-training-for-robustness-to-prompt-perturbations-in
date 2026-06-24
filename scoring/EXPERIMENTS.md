# Experiment Overview

## rte_core

Evaluates the central prompt-perturbation robustness claim on the RTE textual-entailment benchmark. The experiment measures whether a system improves average task performance across multiple equivalent prompt formats while also making predictions more consistent and less format-dependent.

The reproduced runs compare Base, CCE, and F2C using the same Qwen2.5-3B-Instruct backbone, SuperGLUE RTE data, and ten vendored PromptSource/P3 RTE prompt formats. CCE and F2C both improve mean F1, worst-format F1, minimum label recall, and observed agreement while reducing across-format F1 standard deviation relative to Base, so the benchmark captures both benefit and anti-collapse constraint metrics. In the final audited run, CCE is slightly stronger on mean F1, worst-format F1, minimum label recall, and F1 dispersion, while F2C gives the highest observed agreement.

The paper-reported comparison metrics are mean F1, F1 standard deviation, and observed agreement. Worst-format F1 and minimum label recall are reproduction-only diagnostics computed from the same prediction artifacts.
