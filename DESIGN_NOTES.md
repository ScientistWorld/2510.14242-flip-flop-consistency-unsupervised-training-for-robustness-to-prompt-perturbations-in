# Stage 2 Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval.train.evaluate` and writes `scoring/scores_train.json`; the test script calls `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Checked that both scripts enumerate prediction artifacts or accept explicit `NAME=PATH` artifacts instead of hardcoding one method name.
- Checked `eval/train/` and `eval/test/` for cross-imports. The slices duplicate their small metric helpers and do not import from each other.
- Checked that the evaluators score existing `outputs/*_rte/predictions.jsonl` artifacts. They do not import or rerun `method/`, so future method changes affect scores through the prediction artifacts.
- Checked `scoring/reference.json` for paper-agreement metrics. No nonzero metric is shaped as distance to the published paper value.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n scripts/evaluate_train.sh` and `bash -n scripts/evaluate_test.sh`.

## Changed

- Added `worst_format_f1` to both train and test evaluators. This makes shortcut methods that only improve average prompt performance expose a lower held-out floor.
- Added `min_label_recall` to both train and test evaluators. This catches class-collapse or class-skewed shortcuts that can look stable under `observed_agreement`.
- Updated `scoring/reference.json` so every metric has `higher_is_better`, `coefficient`, and `description`.
- Rebalanced metric coefficients to keep `mean_f1` primary while giving robustness and class-coverage metrics enough weight to distinguish genuine prompt-robust improvements from metric gaming.

## Runtime Concerns For The Next Iteration

- The paper markdown path from the prompt was not present on this machine, so this pass used the repository artifacts and existing scoring schema for paper context.
- The runner should regenerate both train and test score files and confirm the new metric keys are present for every method.
- The train/test split is still a stratified 50/50 split over the same RTE prediction artifacts. This is appropriate for artifact-level shortcut detection, but the benchmark currently targets only the RTE core experiment and does not triangulate across the other Table 1 tasks named in `reference.json`.
- The new `min_label_recall` metric assumes binary labels, matching the RTE evaluator default. If the same evaluator is reused for non-binary tasks later, pass the correct `num_labels` through the evaluation path.
