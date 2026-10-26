"""Linear classification heads per active dimension and taxonomy level."""

from collections.abc import Mapping

from torch import Tensor, nn

from arxiv_mrl.models import HeadLogits


class ClassificationHeads(nn.Module):
    def __init__(self, dimensions: tuple[int, ...], class_counts: Mapping[str, int]) -> None:
        super().__init__()
        bad = {level: n for level, n in class_counts.items() if n < 1}
        if bad:
            raise ValueError(f"Every head level needs at least one class; got {bad}")
        self.dimensions = dimensions
        self.class_counts = dict(class_counts)
        self.heads = nn.ModuleDict(
            {
                self._key(d, level): nn.Linear(d, n)
                for d in dimensions
                for level, n in class_counts.items()
            }
        )

    @staticmethod
    def _key(dimension: int, level: str) -> str:
        return f"d{dimension}_{level}"

    def forward(self, embeddings: dict[int, Tensor]) -> HeadLogits:
        """Produce [B,C_level] logits per (dimension, level), without fixed class counts."""
        missing = set(self.dimensions) - set(embeddings)
        if missing:
            raise ValueError(f"Missing embeddings for dimensions {sorted(missing)}")
        return {
            d: {
                level: self.heads[self._key(d, level)](embeddings[d]) for level in self.class_counts
            }
            for d in self.dimensions
        }
