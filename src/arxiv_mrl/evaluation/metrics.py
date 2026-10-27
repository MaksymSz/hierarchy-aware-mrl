"""Classification and valid-taxonomy-path metrics."""

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
)

from arxiv_mrl.data.taxonomy import Taxonomy

logger = logging.getLogger(__name__)


def classification_metrics(
    predictions: Tensor, targets: Tensor, *, num_classes: int
) -> dict[str, float]:
    """[N] category IDs -> accuracy, macro F1, micro F1 over a fixed label universe.

    Primary-category multiclass micro F1 equals accuracy. Macro F1 averages over the
    classes with support in ``targets``; a supported class with no true positives
    scores 0 (zero-division convention). Classes without support are excluded, but
    predicting them still costs the supported classes recall. Both conventions are
    logged as warnings, never zeroed silently.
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

    accuracy = MulticlassAccuracy(num_classes, average="micro")(predictions, targets)
    micro_f1 = MulticlassF1Score(num_classes, average="micro")(predictions, targets)
    f1 = MulticlassF1Score(num_classes, average=None)(predictions, targets)

    support = torch.bincount(targets, minlength=num_classes)
    predicted = torch.bincount(predictions, minlength=num_classes)
    true_pos = torch.bincount(targets[predictions == targets], minlength=num_classes)
    supported = support > 0
    _warn_conventions(support, predicted, true_pos)
    return {
        "accuracy": float(accuracy),
        "macro_f1": float(f1[supported].mean()),
        "micro_f1": float(micro_f1),
        "num_samples": float(predictions.numel()),
        "num_supported_classes": float(supported.sum()),
    }


def _warn_conventions(support: Tensor, predicted: Tensor, true_pos: Tensor) -> None:
    spurious = ((support == 0) & (predicted > 0)).nonzero().flatten().tolist()
    if spurious:
        logger.warning(
            "%d class(es) predicted without support in targets; excluded from macro F1 "
            "(IDs %s, predictions %s)",
            len(spurious),
            spurious[:10],
            predicted[spurious].tolist()[:10],
        )
    missed = ((support > 0) & (true_pos == 0)).nonzero().flatten().tolist()
    if missed:
        logger.warning(
            "%d supported class(es) have no true positives; F1 = 0 by zero-division "
            "convention (IDs %s, support %s)",
            len(missed),
            missed[:10],
            support[missed].tolist()[:10],
        )


def category_to_group_ids(
    label_maps: Mapping[str, Mapping[str, int]], taxonomy: Taxonomy
) -> Tensor:
    """[num_categories] tensor mapping each category ID to its taxonomy group ID."""
    mapping = torch.empty(len(label_maps["category"]), dtype=torch.long)
    for category, category_id in label_maps["category"].items():
        try:
            group = taxonomy.path(category)[0]
            mapping[category_id] = label_maps["group"][group]
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Category {category!r} has no group in taxonomy/label maps") from exc
    return mapping


def collapsed_group_accuracy(
    predictions: Tensor, targets: Tensor, category_to_group: Tensor
) -> float:
    """Accuracy after collapsing category IDs to top-level groups (secondary metric)."""
    if predictions.shape != targets.shape or predictions.ndim != 1 or predictions.numel() == 0:
        raise ValueError("predictions and targets must be non-empty 1-D tensors of equal length")
    num_groups = int(category_to_group.max()) + 1
    metric = MulticlassAccuracy(num_groups, average="micro")
    return float(metric(category_to_group[predictions], category_to_group[targets]))


def confusion_matrix(
    predictions: Tensor, targets: Tensor, *, num_classes: int, normalize: str | None = None
) -> Tensor:
    """[C, C] matrix with rows = true class, columns = predicted class."""
    metric = MulticlassConfusionMatrix(num_classes, normalize=normalize)  # type: ignore[arg-type]
    matrix: Tensor = metric(predictions, targets)
    return matrix


def confusion_matrix_figure(matrix: Tensor, labels: Sequence[str] | None = None) -> Any:
    """Heatmap of a confusion matrix; tick labels only when the class count is readable."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 8))
    ax = figure.subplots()
    image = ax.imshow(matrix.numpy(), cmap="Blues")
    figure.colorbar(image, ax=ax)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    if labels is not None and len(labels) <= 30:
        ticks = range(len(labels))
        ax.set_xticks(ticks, labels, rotation=90)
        ax.set_yticks(ticks, labels)
    return figure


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
