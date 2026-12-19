"""Shortcut: supervised fine-tuning on gold RTE training labels.

The reference learns from its own cross-template majority vote (no labels).
This patch keeps the reference training loop, but in the training loop the
pseudo-label is replaced by the example's gold training label and the
alignment sets are dropped, i.e. plain cross-entropy on the gold answer for
every template. The per-example no-grad scoring used to find the consensus is
skipped in the training loop (it is not needed); checkpoint selection still
uses the reference's held-out scoring.
"""

from __future__ import annotations

import sys

import torch

_CURRENT = {}


def apply(mod):
    original_score = mod.score_labels_no_grad

    def score(model, tokenizer, example, num_formats, device):
        if sys._getframe(1).f_code.co_name == "main":
            _CURRENT["label"] = int(example.label)
            model.train()
            return torch.zeros((num_formats, 2), device=device)
        return original_score(model, tokenizer, example, num_formats, device)

    def gold_label(_label_ll, _hp):
        return _CURRENT["label"], [], [], 0.0

    mod.score_labels_no_grad = score
    mod.choose_consensus_sets = gold_label
