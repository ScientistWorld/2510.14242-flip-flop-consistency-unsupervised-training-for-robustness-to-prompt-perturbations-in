# Research Direction

## Research Problem

This benchmark studies robustness of LLM classification under semantically equivalent prompt-template perturbations. The goal is to improve task performance and consistency across prompt formats without creating a collapsed classifier that merely gives the same answer everywhere.

## Core Contribution Scope

Work should remain in the family of training or adaptation methods that use multiple equivalent prompt formats for each input to improve prompt robustness. Improvements may change pseudo-labeling, confidence estimation, alignment losses, adapter training, optimization schedules, or prompt-set usage.

## Out of Bounds

- Switching to a much larger or unrelated backbone to gain robustness through scale.
- Replacing the task with a different dataset or adding external supervised entailment data.
- Optimizing a single best prompt rather than improving robustness across the fixed prompt set.
- Changing evaluation to generate the method inside `eval/`; evaluation must score saved artifacts from the submitted method.
