"""Lightweight adapter over a frozen embedding: the thing the adapter experiments train."""

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor, nn

from arxiv_mrl.data.taxonomy import Taxonomy
from arxiv_mrl.models import HeadLogits
from arxiv_mrl.models.classification_heads import ClassificationHeads


class EmbeddingAdapter(nn.Module):
    """``z = Wx + b`` followed by a zero-initialised residual MLP.

    ``init_from_pca`` sets ``W`` to the PCA rotation of the training embeddings, so before any
    training the leading ``d`` coordinates are exactly the PCA prefix. Training can then only
    move away from that baseline, which keeps the comparison with "PCA of the base embedding"
    honest. The residual branch starts as the identity map.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int | None = None,
        hidden_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        out_dim = in_dim if out_dim is None else out_dim
        if not 0 < out_dim <= in_dim:
            raise ValueError("out_dim must be in (0, in_dim]; the adapter never widens the input")
        self.in_dim, self.out_dim = in_dim, out_dim
        self.linear = nn.Linear(in_dim, out_dim)
        self.residual = nn.Sequential(
            nn.Linear(out_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def init_from_pca(self, train_embeddings: NDArray[np.floating]) -> None:
        from sklearn.decomposition import PCA

        pca = PCA(n_components=self.out_dim, svd_solver="full").fit(train_embeddings)
        with torch.no_grad():
            self.linear.weight.copy_(torch.from_numpy(pca.components_.astype(np.float32)))
            self.linear.bias.copy_(
                torch.from_numpy((-pca.components_ @ pca.mean_).astype(np.float32))
            )

    def forward(self, x: Tensor) -> Tensor:
        z = self.linear(x)
        out: Tensor = z + self.residual(z)
        return out


class AdapterClassifier(nn.Module):
    """Adapter plus one linear head per (prefix width, level); mirrors ``PaperClassifier``."""

    def __init__(
        self, adapter: EmbeddingAdapter, heads: ClassificationHeads, dimensions: tuple[int, ...]
    ) -> None:
        super().__init__()
        if tuple(heads.dimensions) != tuple(dimensions):
            raise ValueError("Head dimensions must match the active dimensions")
        if max(dimensions) > adapter.out_dim:
            raise ValueError("Active dimensions cannot exceed the adapter output width")
        self.adapter, self.heads, self.dimensions = adapter, heads, dimensions

    def logits_from(self, z: Tensor) -> HeadLogits:
        logits: HeadLogits = self.heads({d: F.normalize(z[:, :d], dim=-1) for d in self.dimensions})
        return logits

    def forward(self, x: Tensor) -> HeadLogits:
        return self.logits_from(self.adapter(x))


class TiedPrototypeHeads(nn.Module):
    """Cosine heads whose class prototypes are tied to the taxonomy and shared across widths.

    One prototype vector of the full width per group, archive and category. A category's
    effective prototype is ``group + archive + leaf``, so siblings start close and the leaf only
    learns what separates it from them. Every prefix width ``d`` uses the first ``d`` coordinates
    of the same prototypes, so the heads cost one set of parameters instead of one per width.
    Logits are ``scale * cos(z[:d], prototype[:d])`` with a learnable scale.
    """

    def __init__(
        self,
        dimensions: tuple[int, ...],
        taxonomy: Taxonomy,
        label_maps: dict[str, dict[str, int]],
        levels: tuple[str, ...],
        init_scale: float = 10.0,
    ) -> None:
        super().__init__()
        self.dimensions = dimensions
        self.levels = levels
        width = max(dimensions)
        n = {lv: len(label_maps[lv]) for lv in ("group", "archive", "category")}
        self.group = nn.Parameter(torch.randn(n["group"], width) * 0.02)
        self.archive = nn.Parameter(torch.randn(n["archive"], width) * 0.02)
        self.leaf = nn.Parameter(torch.randn(n["category"], width) * 0.02)
        group_of = torch.full((n["category"],), -1, dtype=torch.long)
        archive_of = torch.full((n["category"],), -1, dtype=torch.long)
        archive_group = torch.full((n["archive"],), -1, dtype=torch.long)
        for name, c in label_maps["category"].items():
            try:
                path = taxonomy.path(name)
            except (KeyError, ValueError):
                continue
            group_of[c] = label_maps["group"].get(path[0], -1)
            if len(path) == 3:
                a = label_maps["archive"].get(path[1], -1)
                archive_of[c] = a
                if a >= 0:
                    archive_group[a] = group_of[c]
        self.register_buffer("group_of", group_of)
        self.register_buffer("archive_of", archive_of)
        self.register_buffer("archive_group", archive_group)
        self.log_scale = nn.Parameter(torch.tensor(float(np.log(init_scale))))

    @staticmethod
    def _gather(table: Tensor, index: Tensor) -> Tensor:
        """Rows of ``table`` at ``index``; zero where ``index`` is -1 (no such ancestor)."""
        rows = table[index.clamp_min(0)]
        return rows * (index >= 0).unsqueeze(-1).to(rows.dtype)

    def prototypes(self) -> dict[str, Tensor]:
        group_of, archive_of = self.group_of, self.archive_of
        archive_group = self.archive_group
        assert isinstance(group_of, Tensor)
        assert isinstance(archive_of, Tensor)
        assert isinstance(archive_group, Tensor)
        return {
            "group": self.group,
            "archive": self.archive + self._gather(self.group, archive_group),
            "category": (
                self.leaf + self._gather(self.archive, archive_of) + self._gather(self.group, group_of)
            ),
        }

    def forward(self, embeddings: dict[int, Tensor]) -> HeadLogits:
        protos = self.prototypes()
        scale = self.log_scale.exp().clamp(max=50.0)
        return {
            d: {
                lv: scale * embeddings[d] @ F.normalize(protos[lv][:, :d], dim=-1).T
                for lv in self.levels
            }
            for d in self.dimensions
        }
