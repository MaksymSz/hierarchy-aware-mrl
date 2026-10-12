"""Future linear classification heads per active dimension and taxonomy level."""

from torch import Tensor, nn

from arxiv_mrl.models import HeadLogits


class ClassificationHeads(nn.Module):
    def __init__(self, dimensions: tuple[int, ...], class_counts: dict[str, int]) -> None:
        super().__init__()
        self.dimensions = dimensions
        self.class_counts = class_counts

    def forward(self, embeddings: dict[int, Tensor]) -> HeadLogits:
        """Produce [B,C_level] logits per (dimension, level), without fixed class counts."""
        raise NotImplementedError("Per-dimension and per-level linear heads are not implemented")
