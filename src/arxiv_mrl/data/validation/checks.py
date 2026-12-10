"""Individual validation checks over plain dict records (no pandera required)."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Any


def check_unique_ids(records: list[dict[str, Any]]) -> list[str]:
    """Return error messages for any arxiv_id that appears in > 1 split."""
    from arxiv_mrl.data.collector import canonicalize_arxiv_id

    id_to_splits: dict[str, set[str]] = {}
    for r in records:
        cid = canonicalize_arxiv_id(str(r.get("arxiv_id", "")))
        split = str(r.get("split", ""))
        id_to_splits.setdefault(cid, set()).add(split)
    errors = [
        f"arxiv_id {cid!r} appears in multiple splits: {splits}"
        for cid, splits in id_to_splits.items()
        if len(splits) > 1
    ]
    return errors


def check_text_hash_leakage(records: list[dict[str, Any]]) -> list[str]:
    """Return error messages for any text hash that appears in > 1 split."""
    hash_to_splits: dict[str, set[str]] = {}
    for r in records:
        title = str(r.get("title", ""))
        abstract = str(r.get("abstract", ""))
        h = hashlib.sha256(f"{title} {abstract}".encode()).hexdigest()
        split = str(r.get("split", ""))
        hash_to_splits.setdefault(h, set()).add(split)
    errors = [
        f"text hash {h[:8]}... appears in multiple splits: {splits}"
        for h, splits in hash_to_splits.items()
        if len(splits) > 1
    ]
    return errors


def check_split_ratios(
    records: list[dict[str, Any]],
    expected_ratios: tuple[float, float, float],
    tolerance: float = 0.02,
) -> list[str]:
    """Verify actual split ratios are within ±tolerance of expected."""
    counter: Counter[str] = Counter(str(r.get("split", "")) for r in records)
    total = len(records)
    if total == 0:
        return ["No records"]
    split_names = ("train", "val", "test")
    errors: list[str] = []
    for name, expected in zip(split_names, expected_ratios):
        actual = counter.get(name, 0) / total
        if abs(actual - expected) > tolerance:
            errors.append(
                f"Split {name!r}: expected {expected:.3f} ± {tolerance}, "
                f"got {actual:.3f} ({counter.get(name, 0)}/{total})"
            )
    return errors


def check_min_classes_per_split(
    records: list[dict[str, Any]],
    min_classes: int = 2,
) -> list[str]:
    """Verify each split has at least *min_classes* distinct primary categories."""
    by_split: dict[str, set[str]] = {}
    for r in records:
        split = str(r.get("split", ""))
        cat = str(r.get("primary_category", ""))
        by_split.setdefault(split, set()).add(cat)
    errors = [
        f"Split {split!r} has only {len(cats)} class(es); minimum {min_classes}"
        for split, cats in by_split.items()
        if len(cats) < min_classes
    ]
    return errors


def check_dates_in_window(
    records: list[dict[str, Any]],
    from_date: str | None,
    until_date: str | None,
) -> list[str]:
    """Verify submitted_at dates fall within the configured window."""
    if from_date is None and until_date is None:
        return []
    errors: list[str] = []
    _iso_re = re.compile(r"^\d{4}-\d{2}-\d{2}")
    for r in records:
        date_str = str(r.get("submitted_at", ""))[:10]
        if not _iso_re.match(date_str):
            errors.append(f"arxiv_id {r.get('arxiv_id')!r}: invalid date {date_str!r}")
            continue
        if from_date and date_str < from_date:
            errors.append(
                f"arxiv_id {r.get('arxiv_id')!r}: {date_str} < window start {from_date}"
            )
        if until_date and date_str > until_date:
            errors.append(
                f"arxiv_id {r.get('arxiv_id')!r}: {date_str} > window end {until_date}"
            )
    return errors


def check_categories_in_taxonomy(
    records: list[dict[str, Any]],
    taxonomy_categories: set[str],
) -> list[str]:
    """Warn about primary categories not present in the taxonomy."""
    unknown: Counter[str] = Counter()
    for r in records:
        cat = str(r.get("primary_category", ""))
        if cat and cat not in taxonomy_categories:
            unknown[cat] += 1
    return [
        f"Category {cat!r} (×{count}) not in taxonomy"
        for cat, count in unknown.most_common(20)
    ]


def check_cleaning_funnel_ratio(
    cleaning_report: dict[str, Any],
    max_removal_rate: float = 0.30,
) -> list[str]:
    """Fail if more than *max_removal_rate* records were removed by cleaning."""
    rate = float(cleaning_report.get("removal_rate", 0.0))
    if rate > max_removal_rate:
        return [
            f"Cleaning removed {rate:.1%} of records (threshold {max_removal_rate:.0%}). "
            "This usually indicates a cleaning-rule bug."
        ]
    return []
