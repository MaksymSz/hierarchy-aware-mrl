"""Weighted per-dimension, per-level and hierarchy loss composition."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from arxiv_mrl.data.dataset import PaperBatch
from arxiv_mrl.data.taxonomy import Taxonomy
from arxiv_mrl.models import HeadLogits
from arxiv_mrl.utils.config import ExperimentConfig

IGNORE_INDEX = -100
_EPS = 1e-8


@dataclass(frozen=True)
class LossOutput:
    """Total loss plus detached, weight-free components averaged over dimensions."""

    total: Tensor
    components: dict[str, Tensor]


def category_to_group_matrix(
    taxonomy: Taxonomy, label_maps: Mapping[str, Mapping[str, int]]
) -> Tensor:
    """M[c, g] = 1 when category c belongs to group g; rows of unmapped categories are zero."""
    categories, groups = label_maps["category"], label_maps["group"]
    matrix = torch.zeros(len(categories), len(groups))
    for category, c_index in categories.items():
        try:
            group = taxonomy.path(category)[0]
        except (KeyError, ValueError):
            continue
        if group in groups:
            matrix[c_index, groups[group]] = 1.0
    return matrix


class ClassificationLoss(nn.Module):
    def __init__(
        self,
        config: ExperimentConfig,
        taxonomy: Taxonomy,
        *,
        label_maps: Mapping[str, Mapping[str, int]],
        class_weights: Mapping[str, Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.taxonomy = taxonomy
        self.label_maps = label_maps
        self.levels = config.head_levels
        self.use_hierarchy = config.hierarchy_aware and config.loss_weights["hierarchy"] > 0
        for level in self.levels:
            if not label_maps.get(level):
                raise ValueError(f"Label map for level {level!r} is empty")
        for level, weights in (class_weights or {}).items():
            if level in self.levels:
                if weights.numel() != len(label_maps[level]):
                    raise ValueError(f"Class weights for {level!r} do not match its label map")
                self.register_buffer(f"weights_{level}", weights.float())
        if self.use_hierarchy:
            self.register_buffer("cat_to_group", category_to_group_matrix(taxonomy, label_maps))

    def _weights(self, level: str) -> Tensor | None:
        weights = getattr(self, f"weights_{level}", None)
        return weights if isinstance(weights, Tensor) else None

    def _cat_to_group(self) -> Tensor:
        matrix = self.cat_to_group
        assert isinstance(matrix, Tensor)
        return matrix

    def _level_cross_entropy(self, logits: Tensor, batch: PaperBatch, level: str) -> Tensor:
        valid = batch["target_mask"][level].bool()
        if not bool(valid.any()):
            return logits.sum() * 0.0  # keeps the graph; no valid target at this level
        targets = batch["targets"][level].masked_fill(~valid, IGNORE_INDEX)
        return F.cross_entropy(
            logits, targets, weight=self._weights(level), ignore_index=IGNORE_INDEX
        )

    def _hierarchy_term(self, logits: dict[str, Tensor], batch: PaperBatch) -> Tensor:
        """KL(p(group<-category) || softmax(group logits)), averaged over fully labeled rows."""
        valid = (batch["target_mask"]["category"] & batch["target_mask"]["group"]).bool()
        if not bool(valid.any()):
            return logits["group"].sum() * 0.0
        cat_probs = torch.softmax(logits["category"][valid], dim=-1)
        projected = cat_probs @ self._cat_to_group()
        projected = projected / projected.sum(dim=-1, keepdim=True).clamp_min(_EPS)
        group_log_probs = F.log_softmax(logits["group"][valid], dim=-1)
        kl = projected * (torch.log(projected.clamp_min(_EPS)) - group_log_probs)
        return kl.sum(dim=-1).mean()

    def compute(self, logits: HeadLogits, batch: PaperBatch) -> LossOutput:
        """Normalized weighted mean over dimensions; weighted CE per level plus hierarchy term."""
        dim_weights = self.config.dimension_weights
        lam = self.config.loss_weights
        total: Tensor | None = None
        components: dict[str, Tensor] = {}
        weight_sum = 0.0
        for dim, per_level in logits.items():
            level_losses = {
                level: self._level_cross_entropy(per_level[level], batch, level)
                for level in self.levels
            }
            dim_loss = torch.stack([lam[level] * ce for level, ce in level_losses.items()]).sum()
            for level, ce in level_losses.items():
                components[f"ce_{level}"] = components.get(f"ce_{level}", 0.0) + ce.detach()
            if self.use_hierarchy:
                hier = self._hierarchy_term(per_level, batch)
                dim_loss = dim_loss + lam["hierarchy"] * hier
                components["hierarchy"] = components.get("hierarchy", 0.0) + hier.detach()
            weighted: Tensor = dim_weights[dim] * dim_loss
            total = weighted if total is None else total + weighted
            weight_sum += dim_weights[dim]
        if total is None:
            raise ValueError("Logits are empty")
        n_dims = len(logits)
        return LossOutput(
            total / weight_sum,
            {name: value / n_dims for name, value in components.items()},
        )

    def forward(self, logits: HeadLogits, batch: PaperBatch) -> Tensor:
        """Scalar loss; mask absent archive targets and apply explicit YAML weights."""
        return self.compute(logits, batch).total


def info_nce(z1: Tensor, z2: Tensor, temperature: float) -> tuple[Tensor, Tensor]:
    """Symmetric InfoNCE over a batch of paired, L2-normalized views.

    Row i of ``z1`` and ``z2`` are positives; every other row of the opposite view is
    a negative. Returns (loss, fraction of rows whose positive is the top match).
    """
    logits = z1 @ z2.T / temperature
    targets = torch.arange(z1.size(0), device=z1.device)
    loss = 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))
    accuracy = (logits.argmax(dim=1) == targets).float().mean()
    return loss, accuracy


class ContrastiveLoss(nn.Module):
    """Matryoshka InfoNCE: the same contrastive loss on every active prefix width."""

    def __init__(self, config: ExperimentConfig, temperature: float) -> None:
        super().__init__()
        self.dimensions = config.active_dimensions
        self.weights = config.dimension_weights
        self.temperature = temperature

    def compute(self, view1: Tensor, view2: Tensor) -> LossOutput:
        """[B,D] full-width embeddings of two views -> weighted mean loss over prefixes."""
        if view1.size(0) < 2:
            raise ValueError("Contrastive loss needs at least 2 papers per batch")
        total: Tensor | None = None
        components: dict[str, Tensor] = {}
        for dim in self.dimensions:
            z1 = F.normalize(view1[:, :dim], dim=-1)
            z2 = F.normalize(view2[:, :dim], dim=-1)
            loss, accuracy = info_nce(z1, z2, self.temperature)
            components[f"d{dim}/loss"] = loss.detach()
            components[f"d{dim}/pair_acc"] = accuracy.detach()
            weighted = self.weights[dim] * loss
            total = weighted if total is None else total + weighted
        assert total is not None
        components["pair_acc"] = torch.stack(
            [components[f"d{d}/pair_acc"] for d in self.dimensions]
        ).mean()
        return LossOutput(total / sum(self.weights[d] for d in self.dimensions), components)

    def forward(self, view1: Tensor, view2: Tensor) -> Tensor:
        return self.compute(view1, view2).total
