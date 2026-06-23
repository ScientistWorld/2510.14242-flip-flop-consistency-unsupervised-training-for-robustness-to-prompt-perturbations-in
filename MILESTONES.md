# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-23 19:22] - none
- Started from a partially populated F2C reproduction workspace.
- Read the paper markdown and checked the PDF for the missing code-release link.

### [2026-06-23 19:22] - method_runs
- Confirmed the implementation contains the paper's actual F2C computation: strict majority pseudo-labeling, CCE, confidence-based CC/NC split, JSD within CC, and KL alignment from NC to the CC mixture.
- Existing compute artifacts show the method, baseline, and evaluator run end-to-end on RTE.

### [2026-06-23 19:22] - core_claim
- Existing RTE official-validation artifacts show F2C improves mean F1, lowers across-format F1 standard deviation, and increases observed agreement relative to the matching base model.
- Added official-code-release notes and aligned the next run's defaults with the public RTE hyperparameter configuration.

### [2026-06-23 19:25] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the RTE core result is supported, but the checked `core_claim_plus` item was not justified by a separate setting.
- Tightened the runnable code before resubmission by aligning default F2C hyperparameters with the public RTE config, accumulating gradients only on examples with a consensus loss, using PromptSource/P3 RTE templates with template-specific answer verbalizers, restoring paper-style validation mean-F1 checkpoint selection, and making `scripts/reproduce.sh` regenerate Base, CCE, and F2C artifacts from a clean state.

### [2026-06-23 23:04] - core_claim
- Job `c697287e-918` completed Base and CCE under the corrected PromptSource/Qwen2.5-3B setup, then was killed by scheduler node reassignment shortly after F2C training began.
- Base scored mean F1 71.47, std F1 8.71, and observed agreement 78.76; CCE scored mean F1 72.70, std F1 7.47, and observed agreement 79.60.
- Made `scripts/reproduce.sh` resumable and prepared a focused F2C-only retry that preserves the completed Base and CCE artifacts.

## Stop Justification
- Not stopped. Current submission retries the missing F2C run and evaluates it against the completed Base and CCE artifacts.
