"""Flip-Flop Consistency losses for classification prompt variations."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class F2CHyperParams:
    # Defaults match the public RTE configuration from the paper's code release.
    cce_weight: float = 0.4
    beta_jsd: float = 0.35
    tau_unanimous: float = 1.4
    k_max: int = 3
    f_min: float = 0.05
    f_max: float = 0.35
    temperature: float = 2.2


def choose_consensus_sets(
    label_ll: torch.Tensor,
    hp: F2CHyperParams,
) -> tuple[int | None, list[int], list[int], float]:
    """Return consensus label, CC set, NC set, and flip weight.

    label_ll has shape [num_variations, num_labels] and contains
    length-normalized log-likelihoods as in Appendix A.2.
    """

    preds = label_ll.argmax(dim=-1)
    num_variations, num_labels = label_ll.shape
    counts = torch.bincount(preds, minlength=num_labels)
    consensus = int(torch.argmax(counts).item())
    if int(counts[consensus].item()) <= num_variations / 2:
        return None, [], [], 0.0

    majority = [int(i) for i in torch.nonzero(preds == consensus, as_tuple=False).flatten()]
    margins = {}
    for v in majority:
        others = [c for c in range(num_labels) if c != consensus]
        margin = label_ll[v, consensus] - label_ll[v, others].max()
        margins[v] = float(margin.item())

    med = torch.tensor(list(margins.values()), dtype=torch.float32).median().item()
    if len(majority) == num_variations and med >= hp.tau_unanimous:
        return consensus, majority, [], 0.0
    if len(majority) < 2:
        return None, [], [], 0.0

    k = min(hp.k_max, num_variations - 1, len(majority))
    if k < 2:
        return None, [], [], 0.0
    cc = sorted(majority, key=lambda v: margins[v], reverse=True)[:k]
    nc = [v for v in range(num_variations) if v not in cc]
    if not nc:
        return consensus, cc, [], 0.0

    delta = label_ll[cc, consensus].mean() - label_ll[nc, consensus].mean()
    weight = hp.f_min + (hp.f_max - hp.f_min) * torch.sigmoid(delta / hp.temperature)
    return consensus, cc, nc, float(weight.item())


def jsd_to_mixture(log_probs: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon divergence of distributions to their mixture.

    log_probs is [num_members, vocab]. The mixture is detached only by callers
    if desired; for F2C all selected variations are trainable.
    """

    probs = log_probs.exp()
    mixture = probs.mean(dim=0).clamp_min(1e-12)
    return (probs * (log_probs - mixture.log())).sum(dim=-1).mean()


def nc_to_cc_kl(nc_log_probs: torch.Tensor, cc_log_probs: torch.Tensor) -> torch.Tensor:
    cc_mix = cc_log_probs.exp().mean(dim=0).clamp_min(1e-12).detach()
    nc_probs = nc_log_probs.exp()
    return (nc_probs * (nc_log_probs - cc_mix.log())).sum(dim=-1).mean()


def f2c_divergence_loss(
    consensus_log_probs: torch.Tensor,
    cc_indices: list[int],
    nc_indices: list[int],
    flip_weight: float,
    hp: F2CHyperParams,
) -> torch.Tensor:
    if not cc_indices:
        return consensus_log_probs.sum() * 0.0
    cc = consensus_log_probs[cc_indices]
    loss = hp.beta_jsd * jsd_to_mixture(cc)
    if nc_indices and flip_weight > 0:
        loss = loss + flip_weight * nc_to_cc_kl(consensus_log_probs[nc_indices], cc)
    return loss
