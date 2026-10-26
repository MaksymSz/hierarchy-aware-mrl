"""Classification and valid-taxonomy-path metrics."""

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor

from arxiv_mrl.data.taxonomy import Taxonomy


def classification_metrics(
    predictions: Tensor, targets: Tensor, *, num_classes: int
) -> dict[str, float]:
    """[N] category IDs -> accuracy, macro F1, micro F1 over a fixed label universe.

    Primary-category multiclass micro F1 equals accuracy. Macro F1 averages over the
    classes with support in ``targets``; a supported class with no true positives
    scores 0 (zero-division convention). Classes without support are excluded, but
    predicting them still costs the supported classes recall.
    """
    if predictions.shape != targets.shape or predictions.ndim != 1:
        raise ValueError("predictions and targets must be 1-D tensors of equal length")
    if predictions.numel() == 0:
        raise ValueError("Cannot compute metrics on zero samples")
    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    for name, values in (("predictions", predictions), ("targets", targets)):
        if bool((values < 0).any()) or bool((values >= num_classes).any()):
            raise ValueError(f"{name} contain IDs outside [0, {num_classes})")

    n = predictions.numel()
    correct = predictions == targets
    true_pos = torch.bincount(targets[correct], minlength=num_classes).double()
    support = torch.bincount(targets, minlength=num_classes).double()
    predicted = torch.bincount(predictions, minlength=num_classes).double()

    f1 = torch.where(
        support + predicted > 0, 2 * true_pos / (support + predicted).clamp_min(1.0), 0.0
    )
    supported = support > 0
    accuracy = float(correct.sum()) / n
    return {
        "accuracy": accuracy,
        "macro_f1": float(f1[supported].mean()),
        "micro_f1": accuracy,
        "num_samples": float(n),
        "num_supported_classes": float(supported.sum()),
    }


def hierarchical_consistency(
    predicted_paths: Sequence[tuple[str, ...]], taxonomy: Taxonomy
) -> float:
    """Fraction of independently predicted paths matching legal taxonomy paths.

    A path is legal when its last element is a taxonomy category and the path equals
    that category's root-to-leaf path. Report this before constrained decoding; paths
    reconstructed from category labels are consistent by construction and cannot
    measure hierarchy learning.
    """
    if not predicted_paths:
        raise ValueError("Cannot compute consistency on zero paths")
    legal = 0
    for path in predicted_paths:
        try:
            legal += tuple(path) == taxonomy.path(path[-1])
        except (KeyError, ValueError, IndexError):
            continue
    return legal / len(predicted_paths)


def predicted_paths(
    group_ids: Sequence[int],
    archive_ids: Sequence[int],
    category_ids: Sequence[int],
    id_to_label: Mapping[str, Mapping[int, str]],
    taxonomy: Taxonomy,
) -> list[tuple[str, ...]]:
    """Assemble independently predicted (group, archive, category) paths.

    The archive head is ignored when the predicted category has no archive in the
    taxonomy, mirroring the target masks. Unknown categories keep a full path and so
    count as illegal.
    """
    paths: list[tuple[str, ...]] = []
    for g, a, c in zip(group_ids, archive_ids, category_ids, strict=True):
        group = id_to_label["group"][g]
        archive = id_to_label["archive"][a]
        category = id_to_label["category"][c]
        try:
            has_archive = len(taxonomy.path(category)) == 3
        except (KeyError, ValueError):
            has_archive = True
        paths.append((group, archive, category) if has_archive else (group, category))
    return paths
