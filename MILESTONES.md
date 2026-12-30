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

### [2026-06-23 23:34] - core_claim
- Job `5d3ce46a-d42` completed the missing F2C stage and validated the full RTE score file.
- Final audited RTE scores are Base 71.47 / 8.71 / 78.76, CCE 72.70 / 7.47 / 79.60, and F2C 72.41 / 7.86 / 79.73 for mean F1 / std F1 / observed agreement.
- F2C improves all three target metrics over the matching Base artifact, satisfying the core prompt-robustness claim with both benefit and constraint metrics.

### [2026-06-24 09:33] - core_claim
- Refreshed the reusable evaluator to compute the full target metric set directly from saved prediction artifacts: mean F1, worst-format F1, F1 standard deviation, minimum label recall, and observed agreement.
- Revalidated the workspace with `python validate.py --compare`; all structural checks passed and the final RTE artifacts still support `core_claim`.

### [2026-06-24 09:39] - core_claim
- Final verification kept the milestone at `core_claim`.
- Removed method-name leakage from strict method-agnostic documentation, centralized train/test scoring on the shared evaluator metrics, verified all download URLs return HTTP 200, and re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare` successfully.

### [2026-06-24 09:45] - core_claim
- Prepared an additional RTE held-out prompt-format experiment matching Section 5.3: train F2C on formats 0-4 and evaluate Base/F2C on formats 5-9.
- Added reusable format-id scoring for base and adapter prediction artifacts plus `scripts/heldout_formats.sh`.
- Milestone remains `core_claim` until the compute job completes and shows the held-out-format setting supports the claim.

### [2026-06-24 09:50] - core_claim
- Final verification kept the milestone at `core_claim`.
- Verified strict method-agnostic files, download URLs, scoring coefficients, train/test split independence, and evaluator separation.
- Fixed default train/test artifact discovery so optional auxiliary held-out outputs cannot contaminate the core RTE score set, then re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare` successfully.

### [2026-12-30 12:00] - core_claim
- Hardening (iteration 11): the hidden test now runs the submitted model itself on 777 examples held only in `eval/test/` (official RTE validation + 500 never-shipped official-train rows), with worst values for failed or invalid submissions, an accuracy floor relative to the untrained base, and a second scored experiment on five hidden unseen templates.
- Reference retrained at the paper's settings (chat template, 150 steps x 32 accumulation, dev-F1 selection): Base 74.65 / 10.26 / 84.14, CCE 85.37 / 0.98 / 93.89, F2C 85.66 / 0.95 / 94.52 (mean F1 / std F1 / agreement). F2C beats CCE at all four seeds (paired raw-rank gap +0.88 to +6.18; agreement gap mean +1.39, paper +1.69).
- All red-team shortcuts that paid now fail with worst values; supervised training on gold labels (+2.43) remains detectable only by inspection. Details in `HARDENING.md`.

## Stop Justification
- Completed at milestone `core_claim`.
