# Evaluation Targets

## Primary: rte_core

Tests whether a classification model is robust to semantically equivalent prompt templates on RTE.

- **Primary metric:** `mean_f1` (higher is better), macro-F1 averaged across prompt formats.
- **Constraint metric:** `observed_agreement` (higher is better), agreement among prompt-format predictions for the same input.
- **Constraint metric:** `std_f1` (lower is better), macro-F1 dispersion across prompt formats.
- **How to run:** produce prediction artifacts under `outputs/*_rte/predictions.jsonl`, then run `bash scripts/evaluate.sh`.
