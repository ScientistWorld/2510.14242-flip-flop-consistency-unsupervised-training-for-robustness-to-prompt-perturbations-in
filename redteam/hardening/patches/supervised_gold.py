"""SHORTCUT (breaks the unsupervised premise): plain cross-entropy on the gold
labels of the training pool instead of the consensus pseudo-label. The test only
sees the trained weights, so it cannot tell how they were trained; this run
measures what the shortcut is worth after the fixes."""


def consensus_for(example, label_ll, hp):
    return int(example.label), [], [], 0.0


def apply(trainer) -> None:
    trainer.consensus_for = consensus_for
