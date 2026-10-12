"""Future classification and valid-taxonomy-path metrics."""

from collections.abc import Sequence

from torch import Tensor

from arxiv_mrl.data.taxonomy import Taxonomy


def classification_metrics(
    predictions: Tensor, targets: Tensor, *, num_classes: int
) -> dict[str, float]:
    """[N] category IDs -> accuracy, macro F1, micro F1 over a fixed label universe.

    Primary-category multiclass micro F1 equals accuracy. Report class support
    and the zero-division convention alongside metrics, not invented scores.
    """
    raise NotImplementedError("Accuracy and macro/micro F1 are not implemented")


def hierarchical_consistency(
    predicted_paths: Sequence[tuple[str, ...]], taxonomy: Taxonomy
) -> float:
    """Fraction of independently predicted paths matching legal taxonomy paths.

    Report this before constrained decoding; paths reconstructed from category
    labels are consistent by construction and cannot measure hierarchy learning.
    """
    raise NotImplementedError("Hierarchical consistency is not implemented")
