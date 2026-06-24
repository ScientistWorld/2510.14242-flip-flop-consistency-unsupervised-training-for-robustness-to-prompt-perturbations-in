# Verification Report

## Initial Assessment

The workspace started with a claimed `core_claim` milestone and existing RTE artifacts for the base model plus two reproduced paper methods. The implementation, saved outputs, scoring files, and container scripts were present. The claimed milestone was justified: the reproduced RTE artifacts show improvements over the matching base artifact on both benefit and robustness/constraint metrics.

## Issues Found

- **Critical documentation separation issue:** `briefing/evaluation.md` and `scoring/EXPERIMENTS.md` named the reproduced methods and backbone in method-agnostic files. This would leak solution details in from-scratch mode.
- **Minor evaluation maintenance issue:** `eval/train/evaluate.py` and `eval/test/evaluate.py` duplicated metric implementations and depended on NumPy/scikit-learn even though the main evaluator already used shared pure-Python metrics.
- **No portability issue found:** `scripts/download.sh` is self-contained, writes to `data/downloads/`, has no `shared/` references, and every listed HuggingFace target returned HTTP 200 after redirects.

## Fixes Applied

- Rewrote `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, and `scoring/DIRECTION.md` to describe the task, constraints, and scoring protocol without revealing the paper method's architecture or training recipe.
- Centralized train/test slice scoring on `eval.metrics.summarize_prediction_rows`, so all evaluation entry points compute the same metrics from saved prediction artifacts.
- Re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

## Final Judgment

The workspace is ready to serve as a research gym for the RTE core setting. Improve-mode agents can build on the reproduced method and saved artifacts; from-scratch agents can use the method-agnostic task, data, and evaluator without seeing the solution. The main limitation is scope: this gym validates the paper's core claim on RTE, not the full 11-dataset paper table.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: high
- Key limitation: RTE-only core benchmark; higher milestones would require reproducing additional datasets.
