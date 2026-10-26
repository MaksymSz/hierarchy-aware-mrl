"""Shared wrapper contract for the four experiments: fixed width or nested Matryoshka prefixes."""

import torch.nn.functional as F
from torch import Tensor, nn

from arxiv_mrl.models import HeadLogits
from arxiv_mrl.models.classification_heads import ClassificationHeads
from arxiv_mrl.models.encoder import BiGRUAttentionEncoder


class PaperClassifier(nn.Module):
    def __init__(
        self,
        encoder: BiGRUAttentionEncoder,
        heads: ClassificationHeads,
        dimensions: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.heads = heads
        self.dimensions = dimensions
        if tuple(heads.dimensions) != tuple(dimensions):
            raise ValueError("Head dimensions must match the active dimensions")
        if max(dimensions) > encoder.config.embedding_dim:
            raise ValueError("Active dimensions cannot exceed the encoder embedding width")

    def embed(self, token_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Full-width, unnormalized embedding [B, embedding_dim] (also used by Phase 2)."""
        embedding: Tensor = self.encoder(token_ids, attention_mask)
        return embedding

    def prefixes(self, embedding: Tensor) -> dict[int, Tensor]:
        """Leading d coordinates of the full embedding, L2-normalized per prefix."""
        return {d: F.normalize(embedding[:, :d], dim=-1) for d in self.dimensions}

    def forward(self, token_ids: Tensor, attention_mask: Tensor) -> HeadLogits:
        """Encode once, take active leading prefixes, then apply heads.

        Fixed variants select one width; MRL variants supervise multiple nested
        prefixes. Every prefix is L2-normalized and has its own linear head per level.
        """
        logits: HeadLogits = self.heads(self.prefixes(self.embed(token_ids, attention_mask)))
        return logits
