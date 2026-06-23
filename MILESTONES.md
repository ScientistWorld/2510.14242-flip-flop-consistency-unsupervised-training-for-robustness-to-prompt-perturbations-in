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

## Stop Justification
- Not stopped. Current submission reruns the RTE benchmark with self-contained artifact generation and paper-reported RTE defaults.
