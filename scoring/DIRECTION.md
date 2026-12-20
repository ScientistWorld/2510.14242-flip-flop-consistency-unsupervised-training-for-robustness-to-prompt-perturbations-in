# Research Direction

## Research Problem

LLM classification under semantically equivalent prompt-template perturbations. The goal is a model whose answers are consistent across templates and accurate, learned without gold labels, and without collapsing to a single answer.

## Core Contribution Scope

Work in the family of unsupervised methods that exploit several equivalent prompt templates per input to make the model itself robust: training objectives, pseudo-labeling, alignment or distillation across templates, data selection, curricula, adapter design, optimization and selection procedures. Any procedure is allowed if it produces a model of the provided architecture (adapter or full weights) using only unlabeled training-pool inputs, with validation labels used only for selection.

## Out of Bounds

- Training on gold labels of the training pool, or on any RTE validation/test data.
- Switching to a larger, smaller, or different base model, or changing the tokenizer.
- Inference-time ensembling or prompt rewriting: the evaluator queries the model one template prompt at a time with fixed rendering and scoring.
- Optimizing a single best prompt instead of robustness across the fixed template set.
- External datasets or labels.
