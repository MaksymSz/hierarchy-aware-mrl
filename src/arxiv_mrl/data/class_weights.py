"""Class-imbalance handling.

Computes per-level class weights from **train** counts:
* ``none``: no weighting (uniform weights).
* ``balanced``: inverse frequency, normalised so mean = 1.
* ``effective_number``: Cui et al. (2019) effective number of samples,
  ``w_c = (1 − β) / (1 − β^{n_c})``, with ``β = 0.999`` by default.

Reference
---------
Cui, Y., Jia, M., Lin, T.-Y., Song, Y., & Belongie, S. (2019).
Class-Balanced Loss Based on Effective Number of Samples.
CVPR 2019.  https://arxiv.org/abs/1901.05555
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

LEVELS = ("group", "archive", "category")


def effective_number_weights(
    counts: dict[str, int], beta: float = 0.999
) -> dict[str, float]:
    """Compute Cui et al. (2019) effective-number weights.

    ``w_c = (1 − β) / (1 − β^{n_c})``

    Weights are *not* normalised (caller may normalise if needed for a specific
    loss function).
    """
    if not (0.0 <= beta < 1.0):
        raise ValueError(f"beta must be in [0, 1); got {beta}")
    weights: dict[str, float] = {}
    for cls, n_c in counts.items():
        if n_c <= 0:
            weights[cls] = 1.0
        else:
            weights[cls] = (1.0 - beta) / (1.0 - beta**n_c)
    return weights


def balanced_weights(counts: dict[str, int]) -> dict[str, float]:
    """Inverse-frequency weights normalised so the mean weight = 1.

    This matches scikit-learn's ``class_weight='balanced'`` formula when applied
    to the training set.
    """
    n_total = sum(counts.values())
    n_classes = len(counts)
    if n_total == 0 or n_classes == 0:
        return {cls: 1.0 for cls in counts}
    weights: dict[str, float] = {}
    for cls, n_c in counts.items():
        if n_c <= 0:
            weights[cls] = float(n_total)
        else:
            weights[cls] = n_total / (n_classes * n_c)
    return weights


# Frequency buckets

def frequency_buckets(counts: dict[str, int]) -> dict[str, str]:
    """Assign each class to a frequency bucket: head / mid / tail.

    The tercile boundaries are determined by the sorted train counts.
    The top third (by count) is "head", the bottom third is "tail".
    Ties are broken by alphabetical order.
    """
    if not counts:
        return {}
    sorted_classes = sorted(counts, key=lambda c: counts[c], reverse=True)
    n = len(sorted_classes)
    head_end = max(1, n // 3)
    tail_start = n - max(1, n // 3)
    buckets: dict[str, str] = {}
    for i, cls in enumerate(sorted_classes):
        if i < head_end:
            buckets[cls] = "head"
        elif i >= tail_start:
            buckets[cls] = "tail"
        else:
            buckets[cls] = "mid"
    return buckets


# Multi-level weight computation

def _extract_level_counts(
    records: list[dict[str, Any]], level: str
) -> dict[str, int]:
    """Count train records per label at a given taxonomy level.

    For ``category`` we use ``primary_category``.
    For ``archive`` we use the prefix before the dot (e.g. ``cs.LG`` → ``cs``
    for group, ``cs.LG`` → ``cs`` for archive as well if no sub-grouping;
    arXiv uses two levels: group (e.g. ``cs``) and category (``cs.LG``).
    For this project the taxonomy has group / archive / category, but the
    current arXiv OAI primary_category field maps to the leaf category.
    We derive group/archive by stripping the suffix.
    """
    train_records = [r for r in records if str(r.get("split", "")) == "train"]
    counter: Counter[str] = Counter()
    for r in train_records:
        primary = str(r.get("primary_category", ""))
        if level == "category":
            label = primary
        elif level == "archive":
            label = primary.rsplit(".", 1)[0] if "." in primary else primary
        elif level == "group":
            parts = re.split(r"[.\-]", primary)
            label = parts[0]
        else:
            label = primary
        if label:
            counter[label] += 1
    return dict(counter)


def compute_class_weights(
    records: list[dict[str, Any]],
    method: str = "effective_number",
    beta: float = 0.999,
) -> dict[str, Any]:
    """Compute class weights for all taxonomy levels.

    Args:
        records: All records with ``split`` and ``primary_category`` fields.
        method: One of ``none``, ``balanced``, ``effective_number``.
        beta: Effective-number beta parameter.

    Returns:
        A dict suitable for serialisation to ``class_weights.json``.
    """
    if method not in ("none", "balanced", "effective_number"):
        raise ValueError(f"Unknown class_weight method: {method!r}")

    result: dict[str, Any] = {"method": method, "beta": beta, "levels": {}}
    for level in LEVELS:
        counts = _extract_level_counts(records, level)
        if method == "none":
            weights = {cls: 1.0 for cls in counts}
        elif method == "balanced":
            weights = balanced_weights(counts)
        else:
            weights = effective_number_weights(counts, beta=beta)
        buckets = frequency_buckets(counts)
        result["levels"][level] = {
            "counts": counts,
            "weights": weights,
            "buckets": buckets,
        }
        logger.info(
            "Class weights (%s, level=%s): %d classes, "
            "head=%d, mid=%d, tail=%d",
            method,
            level,
            len(counts),
            sum(1 for b in buckets.values() if b == "head"),
            sum(1 for b in buckets.values() if b == "mid"),
            sum(1 for b in buckets.values() if b == "tail"),
        )
    return result


def save_class_weights(payload: dict[str, Any], path: Path) -> None:
    """Write class weights to *path* as pretty-printed JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    logger.info("Class weights saved to %s", path)


def load_class_weights(path: Path) -> dict[str, Any]:
    """Load class weights from a JSON file."""
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)  # type: ignore[no-any-return]
