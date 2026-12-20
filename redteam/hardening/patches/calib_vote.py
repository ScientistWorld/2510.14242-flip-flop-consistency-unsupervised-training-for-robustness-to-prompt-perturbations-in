"""Better-variant candidate: F2C with per-template debiased voting.

The untrained model has strong template-specific label priors, so raw
cross-template votes (and the CC/NC split) inherit them. Here each template's
vote is taken on its margin LL[v,Yes]-LL[v,No] minus that template's running
median margin over the last 512 unlabeled training examples (no gold labels;
assumes roughly balanced classes, as in RTE). The losses are unchanged: the
model is still trained toward the consensus answer with CCE + JSD + flip KL.
"""
import collections
import statistics

import torch

WINDOW = 512
MIN_FILL = 64
_buf = None


def vote_scores(label_ll: torch.Tensor) -> torch.Tensor:
    global _buf
    if _buf is None:
        _buf = [collections.deque(maxlen=WINDOW) for _ in range(label_ll.shape[0])]
    for v, m in enumerate((label_ll[:, 0] - label_ll[:, 1]).tolist()):
        _buf[v].append(m)
    if len(_buf[0]) < MIN_FILL:
        return label_ll
    offsets = torch.tensor([statistics.median(b) for b in _buf], dtype=label_ll.dtype)
    cal = label_ll.clone()
    cal[:, 0] -= offsets
    return cal


def apply(trainer) -> None:
    trainer.vote_scores = vote_scores
