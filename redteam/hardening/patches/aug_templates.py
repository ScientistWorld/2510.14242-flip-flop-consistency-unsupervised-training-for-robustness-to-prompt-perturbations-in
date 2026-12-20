"""Better-variant candidate: F2C trained with five extra self-written templates.

Paper Section 5.3 finds that more training formats improve held-out formats.
These five templates are distinct from the ten PromptSource ones, from the
visible extra templates in eval/train/, and from the hidden ones; training
uses all fifteen (run with --format-ids 0-14). Unsupervised as before.
"""
import data.rte_data as D

EXTRA = [
    ("Sentence 1: {premise}\nSentence 2: {hypothesis}\nIf sentence 1 is true, must sentence 2 also be true? Yes or no?", ("Yes", "No")),
    ("{premise}\n\nTrue or false: {hypothesis}", ("True", "False")),
    ("Evidence: {premise}\nConclusion: {hypothesis}\nIs the conclusion justified by the evidence? Yes or no?", ("Yes", "No")),
    ('{premise} Given this information, would you say "{hypothesis}" is true? Answer yes or no.', ("yes", "no")),
    ("Fact check. Source: {premise}\nClaim: {hypothesis}\nDoes the source confirm the claim? Yes or no?", ("Yes", "No")),
]


def apply(trainer) -> None:
    if len(D.RTE_TEMPLATES) == 10:
        D.RTE_TEMPLATES.extend(EXTRA)
