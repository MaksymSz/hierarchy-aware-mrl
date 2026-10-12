"""Shared wrapper contract for the four experiments; implementation intentionally deferred."""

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

    def forward(self, token_ids: Tensor, attention_mask: Tensor) -> HeadLogits:
        """Encode once, take active leading prefixes, then apply heads.

        Fixed variants select one width; MRL variants supervise multiple nested
        prefixes. Prefix normalization and parameter sharing require an experiment
        decision before implementation. No behavior is fabricated here.
        """
        raise NotImplementedError("Fixed/MRL model composition is not implemented")
