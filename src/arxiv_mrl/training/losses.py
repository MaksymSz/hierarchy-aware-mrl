"""Future weighted per-dimension, per-level and hierarchy loss composition."""

from collections.abc import Mapping

from torch import Tensor, nn

from arxiv_mrl.data.dataset import PaperBatch
from arxiv_mrl.data.taxonomy import Taxonomy
from arxiv_mrl.models import HeadLogits
from arxiv_mrl.utils.config import ExperimentConfig


class ClassificationLoss(nn.Module):
    def __init__(
        self,
        config: ExperimentConfig,
        taxonomy: Taxonomy,
        *,
        label_maps: Mapping[str, Mapping[str, int]],
    ) -> None:
        super().__init__()
        self.config = config
        self.taxonomy = taxonomy
        self.label_maps = label_maps

    def forward(self, logits: HeadLogits, batch: PaperBatch) -> Tensor:
        """Scalar loss; mask absent archive targets and apply explicit YAML weights.

        Planned reduction: normalized weighted mean across dimensions and valid
        targets at each level, plus weighted hierarchy term. The proposed hierarchy
        term and handling of zero valid targets require implementation and tests.
        """
        raise NotImplementedError("Classification and hierarchy-aware losses are not implemented")
