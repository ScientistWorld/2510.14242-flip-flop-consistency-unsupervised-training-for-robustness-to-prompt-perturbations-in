# Problem Definition

Large language models used for classification should give stable answers when a task input is expressed through different semantically equivalent prompt templates. In practice, surface changes such as wording, formatting, separators, label rendering, or template style can shift predictions and create large variation in reported performance.

## Research Question

Can a model be made more robust to prompt-template perturbations in an unsupervised setting, improving agreement across equivalent prompt formats without sacrificing task accuracy?

## Why It Matters

Prompt sensitivity makes benchmark results and deployed decisions depend on arbitrary formatting choices. A good solution would make classification behavior more reliable, reduce prompt-selection overhead, and support fairer multi-prompt evaluation.

## Success Criteria

A successful system should:

- improve average task performance across prompt templates;
- increase prediction agreement among templates for the same input;
- reduce performance variance across templates;
- avoid trivial collapse, such as predicting one label consistently while harming F1;
- generalize beyond the exact dataset or prompt templates used for training.
