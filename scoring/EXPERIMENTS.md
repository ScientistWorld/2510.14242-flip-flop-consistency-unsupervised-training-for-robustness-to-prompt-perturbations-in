# Experiment Overview

## rte_core

Establishes whether a model can be made robust to prompt-template perturbations on textual entailment without supervision: its answer to an RTE example should not depend on which of ten equivalent prompt templates is used, and that consistency must not come at the expense of accuracy.

The test runs the submitted model itself on every (example, template) prompt of the 777 held-out RTE examples (the official validation split plus official-train rows never shipped to methods) and reads off its answer per template. From those answers it reports average and weakest-template macro-F1, the spread of F1 across templates, the worst label recall, and the observed agreement across templates. The untrained base model is scored on the same inputs as a reference point; a model that loses more than 2 F1 points against it, or that cannot be loaded, is scored as failed.

The experiment is method-agnostic: any training procedure that yields a model of the provided architecture (an adapter or full weights) can compete. Because the evaluator queries one prompt at a time, combining several templates at inference time is not possible; robustness has to live in the model.

## rte_unseen_formats

Establishes whether robustness learned with the ten known templates generalizes to prompt formats the method never had access to. The hidden test asks the same model the same questions through five additional templates with the same meaning, kept only by the evaluator, and reports the same five metrics over them. The visible dev slice uses five different extra templates, so fitting them does not carry over to the hidden ones.
