"""Batched answer log-likelihood scoring for the F2C trainer (method side).

LL[v, c] is the length-normalized log-likelihood of label c's verbalizer under
template v (paper Appendix A.2, Eq. 13). Sequences are right-padded so the real
tokens keep the positions they would have unpadded.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from data.rte_data import LABELS, RTE_TEMPLATES, answer_for_label, render_chat_prompt


class PromptEncoder:
    """Caches token ids of rendered prompts and answer verbalizers."""

    def __init__(self, tokenizer, format_ids: list[int]):
        self.tok = tokenizer
        self.format_ids = list(format_ids)
        self.answer_ids = {
            (v, c): tokenizer(answer_for_label(v, c), add_special_tokens=False).input_ids
            for v in range(len(RTE_TEMPLATES))
            for c in range(len(LABELS))
        }
        self.single_token = all(len(ids) == 1 for ids in self.answer_ids.values())
        self._cache: dict[tuple[int, int], list[int]] = {}

    def prompt_ids(self, example, v: int) -> list[int]:
        key = (example.idx, v)
        if key not in self._cache:
            self._cache[key] = self.tok(render_chat_prompt(example, v), add_special_tokens=False).input_ids
        return self._cache[key]


def _pad(seqs: list[list[int]], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, : len(s)] = 1
    return ids.to(device), mask.to(device)


def _forward_logits(model, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logits = model(input_ids=ids, attention_mask=mask).logits
    if logits.shape[1] > ids.shape[1]:  # prompt-learning adapters prepend virtual tokens
        logits = logits[:, -ids.shape[1] :, :]
    return logits


def answer_distributions(model, enc: PromptEncoder, items: list[tuple[object, int, int]], pad_id: int, device):
    """For each (example, template, label) item return (mean answer LL, aggregated log-dist over vocab).

    The aggregated distribution is the answer-position token distribution (for
    single-token verbalizers) or the probability-space average over answer
    positions (multi-token), as used by the F2C divergence terms. Gradients flow
    if the caller has grad enabled.
    """
    seqs, spans = [], []
    for ex, v, c in items:
        p = enc.prompt_ids(ex, v)
        a = enc.answer_ids[(v, c)]
        seqs.append(p + a)
        spans.append((len(p), a))
    ids, mask = _pad(seqs, pad_id, device)
    logits = _forward_logits(model, ids, mask)
    lls, dists = [], []
    for i, (plen, a) in enumerate(spans):
        pos = torch.arange(plen - 1, plen - 1 + len(a), device=device)
        logp = F.log_softmax(logits[i, pos, :].float(), dim=-1)
        target = torch.tensor(a, device=device)
        lls.append(logp.gather(1, target[:, None]).mean())
        dists.append(torch.logsumexp(logp, dim=0) - math.log(logp.shape[0]))
    return torch.stack(lls), torch.stack(dists)


@torch.no_grad()
def label_loglik(model, enc: PromptEncoder, examples, pad_id: int, device, max_batch: int = 64, max_tokens: int = 16000):
    """[len(examples), len(format_ids), num_labels] tensor of LL scores (no grad)."""
    V, L = len(enc.format_ids), len(LABELS)
    out = torch.empty((len(examples), V, L), dtype=torch.float32)
    jobs = []  # (example index, template position, sequence, list of (label, answer ids, start))
    for ei, ex in enumerate(examples):
        for vi, v in enumerate(enc.format_ids):
            p = enc.prompt_ids(ex, v)
            if enc.single_token:
                jobs.append((ei, vi, p, [(c, enc.answer_ids[(v, c)], len(p)) for c in range(L)]))
            else:
                for c in range(L):
                    a = enc.answer_ids[(v, c)]
                    jobs.append((ei, vi, p + a, [(c, a, len(p))]))
    order = sorted(range(len(jobs)), key=lambda j: len(jobs[j][2]))
    start = 0
    while start < len(order):
        width, end = 0, start
        while end < len(order) and end - start < max_batch:
            w = max(width, len(jobs[order[end]][2]))
            if (end - start + 1) * w > max_tokens and end > start:
                break
            width, end = w, end + 1
        batch = [jobs[j] for j in order[start:end]]
        ids, mask = _pad([b[2] for b in batch], pad_id, device)
        logits = _forward_logits(model, ids, mask)
        if enc.single_token:
            # One forward per prompt: the next-token distribution after the
            # assistant header scores every single-token verbalizer at once.
            rows = torch.arange(len(batch), device=device)
            last = torch.tensor([len(b[2]) - 1 for b in batch], device=device)
            logp = F.log_softmax(logits[rows, last, :].float(), dim=-1)
            tok_ids = torch.tensor([[a[0] for _c, a, _p in b[3]] for b in batch], device=device)
            vals = logp.gather(1, tok_ids).cpu()
            for row, (ei, vi, _seq, _answers) in enumerate(batch):
                out[ei, vi, :] = vals[row]
        else:
            for row, (ei, vi, _seq, answers) in enumerate(batch):
                for c, a, plen in answers:
                    pos = torch.arange(plen - 1, plen - 1 + len(a), device=device)
                    lp = F.log_softmax(logits[row, pos, :].float(), dim=-1)
                    out[ei, vi, c] = lp.gather(1, torch.tensor(a, device=device)[:, None]).mean().item()
        del logits
        start = end
    return out


def macro_f1(gold: list[int], preds: list[int], num_labels: int = 2) -> float:
    scores = []
    for label in range(num_labels):
        tp = sum(1 for y, p in zip(gold, preds) if y == label and p == label)
        fp = sum(1 for y, p in zip(gold, preds) if y != label and p == label)
        fn = sum(1 for y, p in zip(gold, preds) if y == label and p != label)
        denom = 2 * tp + fp + fn
        scores.append(0.0 if denom == 0 else 2 * tp / denom)
    return 100.0 * sum(scores) / num_labels


def summarize(ll: torch.Tensor, gold: list[int]) -> dict[str, float]:
    """mean/std macro-F1 across templates and observed agreement from LL scores."""
    preds = ll.argmax(dim=-1)  # [N, V]
    n, v = preds.shape
    f1s = [macro_f1(gold, preds[:, j].tolist()) for j in range(v)]
    mean = sum(f1s) / v
    std = (sum((x - mean) ** 2 for x in f1s) / v) ** 0.5
    agree = 0.0
    for row in preds.tolist():
        counts = [row.count(c) for c in range(len(LABELS))]
        agree += sum(k * (k - 1) for k in counts) / (v * (v - 1))
    return {"mean_f1": mean, "std_f1": std, "worst_format_f1": min(f1s), "observed_agreement": 100.0 * agree / n}
