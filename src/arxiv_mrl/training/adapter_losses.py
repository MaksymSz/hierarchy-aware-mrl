"""Extra adapter objectives: hierarchical contrastive loss and neighbourhood preservation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

LEVELS = ("group", "archive", "category")


def hierarchical_contrastive(
    z: Tensor,
    targets: dict[str, Tensor],
    masks: dict[str, Tensor],
    level_weights: dict[str, float],
    temperature: float,
) -> Tensor:
    """Supervised contrastive loss whose positives are papers sharing a label at any level.

    A pair's positive weight is the sum of ``level_weights`` over the levels where both papers
    have the same (valid) label, so a same-category pair pulls harder than a same-group pair
    (HiMulConE-style level-dependent penalties). ``z`` must be L2-normalised, shape [B, d].
    """
    n = z.size(0)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    pos = torch.zeros(n, n, device=z.device)
    for lv, w in level_weights.items():
        valid = masks[lv].bool()
        same = (targets[lv][:, None] == targets[lv][None, :]) & valid[:, None] & valid[None, :]
        pos = pos + w * same.float()
    pos = pos.masked_fill(eye, 0.0)
    logits = (z @ z.T / temperature).masked_fill(eye, float("-inf"))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    log_prob = log_prob.masked_fill(eye, 0.0)
    mass = pos.sum(dim=1)
    anchors = mass > 0
    if not bool(anchors.any()):
        return z.sum() * 0.0
    per_anchor = -(pos * log_prob).sum(dim=1)[anchors] / mass[anchors]
    return per_anchor.mean()


def similarity_preservation(z: Tensor, base: Tensor) -> Tensor:
    """MSE between the batch's pairwise cosine similarities before and after the adapter.

    Keeps each paper's neighbourhood under the frozen base embedding (the pairwise term of
    Matryoshka-Adaptor). Both inputs are L2-normalised, shapes [B, d] and [B, D].
    """
    return F.mse_loss(z @ z.T, base @ base.T)
