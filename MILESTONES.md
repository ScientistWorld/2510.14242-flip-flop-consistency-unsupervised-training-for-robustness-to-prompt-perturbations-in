# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
