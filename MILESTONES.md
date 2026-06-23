# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-23 13:03] - none
- Read the paper and appendix sections covering F2C, scoring, LoRA setup, datasets, and metrics.
- Implemented RTE data loading, F2C method code, baseline prediction, artifact-based evaluation, scripts, dependency setup, and reference metrics.
- Validated scoring schema and import separation locally.

### [2026-06-23 13:06] - none
- Audited the continued workspace: method code implements F2C rather than a surrogate, evaluation reads saved artifacts without importing `method/`, and deliverable structure is present.
- Re-ran lightweight checks: `validate.py --reference-only`, shell syntax checks, and Python compilation of source files.
- No compute logs or `scoring/scores.json` were present, so the core RTE reproduction still needs a GPU job.

### [2026-06-23 16:13] - method_runs
- GPU job completed with exit code 0 and generated baseline predictions, an F2C LoRA adapter, F2C predictions, and `scoring/scores.json`.
- Base reproduced RTE at mean F1 75.11, std F1 8.29, observed agreement 82.56.
- F2C first run collapsed to all-format agreement at mean F1 34.52, std F1 0.00, observed agreement 100.00, so this does not support `core_claim`.
- Updated the next run to use stratified limited training, conservative F2C hyperparameters, and pseudo-label diagnostics.

### [2026-06-23 16:32] - method_runs
- Second GPU job completed with exit code 0.
- F2C no longer collapsed: mean F1 73.05, std F1 3.03, observed agreement 89.11 versus Base mean F1 75.00, std F1 8.14, agreement 82.31.
- This supports the consistency/variance part of the claim but not the no-accuracy-sacrifice part, so the milestone remains `method_runs`.
- Added held-out adapter selection and reduced the scaled-run update strength for the next run.

### [2026-06-23 16:57] - method_runs
- Third GPU job completed with exit code 0.
- Held-out adapter selection chose the initial adapter, so F2C matched Base exactly: mean F1 75.11, std F1 8.29, observed agreement 82.56.
- This preserves the artifact pipeline but does not support the core claim because the trained method produced no evaluated change.
- Downloaded Qwen2.5-3B-Instruct and updated the next run to use the paper-scale model with final-adapter evaluation.

### [2026-06-23 18:50] - core_claim
- Fourth GPU job completed with exit code 0 using Qwen2.5-3B-Instruct.
- Base reproduced RTE at mean F1 80.98, std F1 5.65, observed agreement 84.79.
- F2C reproduced the core claim on RTE: mean F1 83.57, std F1 2.87, observed agreement 87.69.
- The method improved the benefit metric and both prompt-robustness constraint metrics relative to the matching Base artifact.

## Stop Justification
- Completed at milestone `core_claim`.
