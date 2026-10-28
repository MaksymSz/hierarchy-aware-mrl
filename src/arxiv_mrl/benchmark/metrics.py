"""NumPy-only metrics for benchmark cells (same conventions as ``evaluation.metrics``)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.floating[Any]]


def _check(y_true: IntArray, y_pred: IntArray) -> None:
    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise ValueError("y_true and y_pred must be 1-D arrays of equal length")
    if y_true.size == 0:
        raise ValueError("Cannot compute metrics on zero samples")


def accuracy(y_true: IntArray, y_pred: IntArray) -> float:
    _check(y_true, y_pred)
    return float((y_true == y_pred).mean())


def per_class_f1_recall(y_true: IntArray, y_pred: IntArray) -> tuple[FloatArray, FloatArray, IntArray]:
    """F1 and recall for every class with support, plus those class ids."""
    _check(y_true, y_pred)
    size = int(max(y_true.max(), y_pred.max())) + 1
    support = np.bincount(y_true, minlength=size)
    predicted = np.bincount(y_pred, minlength=size)
    true_pos = np.bincount(y_true[y_true == y_pred], minlength=size)
    classes = np.flatnonzero(support > 0)
    f1 = 2.0 * true_pos[classes] / (support[classes] + predicted[classes])
    recall = true_pos[classes] / support[classes]
    return f1, recall, classes.astype(np.int64)


def macro_f1(y_true: IntArray, y_pred: IntArray) -> float:
    """Mean F1 over classes with support; a supported class with no hits scores 0."""
    f1, _, _ = per_class_f1_recall(y_true, y_pred)
    return float(f1.mean())


def balanced_accuracy(y_true: IntArray, y_pred: IntArray) -> float:
    _, recall, _ = per_class_f1_recall(y_true, y_pred)
    return float(recall.mean())


def top_k_accuracy(proba: FloatArray, y_true: IntArray, k: int) -> float:
    if proba.shape[0] != y_true.shape[0] or y_true.size == 0:
        raise ValueError("proba and y_true must be non-empty and aligned")
    k = min(k, proba.shape[1])
    top = np.argpartition(-proba, k - 1, axis=1)[:, :k]
    return float((top == y_true[:, None]).any(axis=1).mean())


def top_k_ids(proba: FloatArray, k: int) -> IntArray:
    """[N, k] category ids ordered by decreasing probability."""
    k = min(k, proba.shape[1])
    order = np.argsort(-proba, axis=1, kind="stable")[:, :k]
    return order.astype(np.int64)


def group_accuracy(
    y_pred: IntArray, y_true: IntArray, category_to_group: IntArray
) -> float:
    """Accuracy after collapsing category ids to their taxonomy group."""
    _check(y_true, y_pred)
    return float((category_to_group[y_pred] == category_to_group[y_true]).mean())


def score_predictions(
    proba: FloatArray,
    y_true: IntArray,
    valid: NDArray[np.bool_],
    category_to_group: IntArray,
) -> dict[str, float]:
    """All per-cell test metrics on the rows that have a category label."""
    if not bool(valid.any()):
        raise ValueError("No labeled rows to score")
    scored = proba[valid]
    truth = y_true[valid]
    pred = scored.argmax(axis=1).astype(np.int64)
    acc = accuracy(truth, pred)
    return {
        "accuracy": acc,
        "micro_f1": acc,
        "macro_f1": macro_f1(truth, pred),
        "balanced_accuracy": balanced_accuracy(truth, pred),
        "top3_accuracy": top_k_accuracy(scored, truth, 3),
        "group_accuracy": group_accuracy(pred, truth, category_to_group),
        "num_samples": float(truth.size),
        "num_supported_classes": float(np.unique(truth).size),
    }
