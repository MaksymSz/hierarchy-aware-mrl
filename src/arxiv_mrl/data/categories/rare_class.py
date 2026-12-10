"""Rare-class policy and unseen-in-train category reporting."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterable
from typing import Any

logger = logging.getLogger(__name__)


def _parent(code: str) -> str:
    """Return the archive/group parent of *code*.

    * ``cs.LG`` → ``cs``
    * ``astro-ph.GA`` → ``astro-ph``
    * ``math-ph`` → ``math-ph``  (leaf archive — unchanged)
    * ``cs`` → ``cs``  (already at group level)
    """
    if "." in code:
        return code.rsplit(".", 1)[0]
    return code


def synthetic_other_categories(taxonomy_categories: Iterable[str]) -> set[str]:
    """Every ``<parent>.other`` bucket :func:`apply_rare_class_policy`'s
    ``merge_to_parent`` policy can produce from *taxonomy_categories*.

    Downstream taxonomy-membership checks (e.g. processed-stage validation)
    must include this set, or every record legitimately remapped to a
    synthetic bucket will be flagged as an unknown category.
    """
    return {
        f"{_parent(cat)}.other" for cat in taxonomy_categories if _parent(cat) != cat
    }


def apply_rare_class_policy(
    records: list[dict[str, Any]],
    train_category_counts: Counter[str],
    min_support: int,
    policy: str,
    taxonomy_categories: set[str],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Remap or drop categories with fewer than *min_support* train examples.

    Args:
        records: All records (train + val + test).
        train_category_counts: ``Counter`` of primary_category on **train only**.
        min_support: Minimum required occurrences in train.
        policy: One of ``merge_to_parent``, ``drop``, ``keep``.
        taxonomy_categories: Set of valid category codes in the taxonomy.

    Returns:
        (updated_records, remap): updated records and a dict mapping rare codes
        to their replacement (or ``"__drop__"`` for the drop policy).
    """
    rare: set[str] = {
        cat for cat, cnt in train_category_counts.items()
        if cnt < min_support
    }
    remap: dict[str, str] = {}
    if policy == "keep" or not rare:
        return records, remap

    for cat in rare:
        if policy == "merge_to_parent":
            parent = _parent(cat)
            if parent == cat:
                remap[cat] = "__drop__"
            else:
                synthetic = f"{parent}.other"
                remap[cat] = synthetic
        elif policy == "drop":
            remap[cat] = "__drop__"

    updated: list[dict[str, Any]] = []
    dropped = 0
    remapped = 0
    for r in records:
        primary = str(r.get("primary_category", ""))
        replacement = remap.get(primary)
        if replacement == "__drop__":
            dropped += 1
            continue
        if replacement is not None:
            r = dict(r)
            r["primary_category"] = replacement
            remapped += 1
        updated.append(r)

    logger.info(
        "Rare-class policy=%s: %d rare categories, %d records remapped, %d dropped",
        policy,
        len(rare),
        remapped,
        dropped,
    )
    return updated, remap


def report_unseen_categories(
    records: list[dict[str, Any]],
    train_labels: set[str],
) -> dict[str, dict[str, int]]:
    """Count unseen categories per split and log a warning.

    Returns a dict ``{split: {category: count}}`` for categories not in
    *train_labels*.  These records are NOT dropped but are flagged so that
    evaluation code can exclude them from category-level metrics.
    """
    unseen_by_split: dict[str, Counter[str]] = {}
    for r in records:
        split = str(r.get("split", "unknown"))
        if split == "train":
            continue
        primary = str(r.get("primary_category", ""))
        if primary not in train_labels:
            unseen_by_split.setdefault(split, Counter())[primary] += 1

    report: dict[str, dict[str, int]] = {}
    for split, counter in unseen_by_split.items():
        report[split] = dict(counter.most_common())
        total = sum(counter.values())
        logger.warning(
            "Unseen-in-train categories in %s split: %d records across %d categories",
            split,
            total,
            len(counter),
        )
    return report
