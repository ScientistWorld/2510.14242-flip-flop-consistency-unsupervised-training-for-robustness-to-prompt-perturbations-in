# Evaluation Targets

## Primary: rte_core

Tests whether a model's classification on RTE is robust to ten semantically equivalent prompt templates without losing accuracy, on a 777-example hidden test (the official validation split plus 500 held-out official-train rows).

- **Primary metric:** `mean_f1` (higher is better), macro-F1 averaged across templates. Coefficient 1.0.
- **Consistency metric:** `observed_agreement` (higher is better), agreement among templates for the same input (the paper's headline metric). Coefficient 0.6.
- **Constraint metric:** `std_f1` (lower is better), macro-F1 dispersion across templates. Coefficient 0.35.
- **Constraint metric:** `worst_format_f1` (higher is better), the weakest template's macro-F1. Coefficient 0.5.
- **Constraint metric:** `min_label_recall` (higher is better), the worst label recall across templates, catching label collapse. Coefficient 0.35.
- **Hard constraint:** a model whose `mean_f1` is more than 2 points below the untrained base model on the same inputs (or below 60) is scored as failed (worst value of every metric).
- **How to run:** save the trained model to `outputs/<name>/model/`, then `bash scripts/evaluate_train.sh` (visible dev slice); the hidden test uses the same interface.

The paper reports `mean_f1`, `std_f1`, and `observed_agreement` (Table 1). `worst_format_f1` and `min_label_recall` are gym diagnostics computed from the same predictions.

## Secondary: rte_unseen_formats

Tests whether the robustness carries over to prompt formats never seen in training (paper Section 5.3 and abstract): the same five metrics on five further templates that exist only in the hidden evaluator (the visible dev slice uses five different extra templates). Weight 0.25 against 0.75 for `rte_core`; same metric coefficients. A method failed on `rte_core` is failed here too. The paper's Figure 2 values for its own held-out-format split are kept in `scoring/reference.json` as a guide only.
