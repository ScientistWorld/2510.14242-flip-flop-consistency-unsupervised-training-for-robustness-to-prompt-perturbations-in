# Progress

## What Works

- Paper analysis completed for the core method and RTE benchmark.
- Implemented RTE prompt-format data loader with ten semantically equivalent templates.
- Implemented the paper's F2C computation: strict-majority pseudo-labeling, CCE over consensus answers, confidence-based CC/NC split, JSD within the confident consensus set, and KL alignment from remaining formats to the confident mixture.
- Implemented base-model and F2C prediction artifact generation plus method-agnostic evaluation over saved artifacts.
- Verified `scripts/download.sh` uses reachable Hugging Face URLs for SuperGLUE RTE and Qwen2.5-1.5B-Instruct.
- Continuation audit on 2026-06-23 found the implementation identifiable as the paper's actual F2C algorithm and evaluation independent from `method/`.
- First compute job completed end-to-end, produced checkpoints and prediction artifacts, and validated `scoring/scores.json`.

## Results

- RTE official validation, ten prompt formats:
  - Base: mean F1 75.11, std F1 8.29, observed agreement 82.56.
  - F2C first run: mean F1 34.52, std F1 0.00, observed agreement 100.00.
  - F2C second run: mean F1 73.05, std F1 3.03, observed agreement 89.11, compared with its rerun Base at mean F1 75.00, std F1 8.14, agreement 82.31.
- The first run establishes `method_runs` only. The second run shows the intended consistency effect but still does not support the full core claim because mean F1 remains below Base by about 1.95 points.

## Remaining

- Run the calibrated rerun with lower update strength and holdout-based adapter selection.
- Inspect the new `train_stats.json` selection history if mean F1 still lags Base.
- If RTE core succeeds, expand to held-out-format evaluation or another dataset.

## Issues

- The paper used Qwen2.5-3B-Instruct. This workspace currently has Qwen2.5-1.5B-Instruct cached, so the first reproduction uses the same method at smaller model scale to fit available resources.
- The first F2C run overfit/collapsed to label `yes`, improving agreement only by making every prompt output the same label. Stratified limited training and conservative hyperparameters fixed the collapse, but the second run still traded off accuracy for consistency.

## Deviations from Paper

- **Model scale:** the paper fine-tunes Qwen2.5-3B-Instruct. This reproduction uses Qwen2.5-1.5B-Instruct for the first RTE run because it is already available in the shared model cache and keeps the full F2C procedure within budget.
- **Prompt templates:** the paper uses PromptSource/P3 templates. This reproduction implements ten fixed RTE templates directly in `data/rte_data.py` to keep compute-node evaluation offline and portable.
- **Experiment coverage:** the paper evaluates 11 datasets. The current core target is RTE first; additional datasets remain future expansion after the core run is validated.
- **Scaled-run hyperparameters:** after the first scaled run collapsed, later runs lower learning rate and loss weights while preserving the same F2C computation. This is a stability adjustment for the smaller 1.5B model and limited-step reproduction, not a replacement of the method.
- **Checkpoint selection:** the next run uses labels only from the held-out split carved from the official training set for adapter selection, matching the paper's model-selection setting rather than using the official validation/test split for selection.
