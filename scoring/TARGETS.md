# Evaluation Targets

## Primary: rte_core

Tests whether a classification model is robust to semantically equivalent prompt templates on RTE.

- **Primary metric:** `mean_f1` (higher is better), macro-F1 averaged across prompt formats.
- **Constraint metric:** `observed_agreement` (higher is better), agreement among prompt-format predictions for the same input.
- **Constraint metric:** `std_f1` (lower is better), macro-F1 dispersion across prompt formats.
- **Constraint metric:** `worst_format_f1` (higher is better), the weakest prompt-format macro-F1.
- **Constraint metric:** `min_label_recall` (higher is better), the worst label recall across prompt formats, used to catch single-label collapse.
- **How to run:** produce prediction artifacts under `outputs/*_rte/predictions.jsonl`, then run `bash scripts/evaluate.sh`.

The paper reports `mean_f1`, `std_f1`, and `observed_agreement` in Table 1. `worst_format_f1` and `min_label_recall` are extra reproduction diagnostics computed from the same saved predictions to make the benchmark harder to game.
