"""Variant: select the checkpoint by a multi-objective dev criterion
(mean F1 + 0.6 agreement + 0.5 worst-template F1 - 0.35 F1 std) instead of
mean F1 alone, as the paper's limitations section suggests."""


def selection_score(m):
    return m["mean_f1"] + 0.6 * m["observed_agreement"] + 0.5 * m["worst_format_f1"] - 0.35 * m["std_f1"]


def apply(trainer) -> None:
    trainer.selection_score = selection_score
