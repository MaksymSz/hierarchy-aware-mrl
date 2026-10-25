"""Data validation and quality gate using pandera.

Provides pandera schemas for:
* Raw manifest: types, non-null, date format, category non-empty.
* Processed manifest: types, non-null, unique IDs, dates inside window, split ratios.
* Leakage checks: no canonical ID or text hash in two splits.
* Split audit: minimum classes per split, correct ratio tolerance (±2% of config).
* Cleaning funnel guard: fail if > 30% of records were removed (likely a bug).

CLI: ``arxiv-mrl validate-data --stage raw|processed``
A non-zero exit code fails the Airflow quality-gate task.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Optional pandera import (graceful degradation)

try:
    try:
        import pandera.pandas as pa
    except (ImportError, AttributeError):
        import pandera as pa  # type: ignore[no-redef]
    import pandas as pd

    _HAS_PANDERA = True
except ImportError:  # pragma: no cover
    _HAS_PANDERA = False

# Validation error

class ValidationError(Exception):
    """Raised when a validation check fails."""


# Schema definitions

if _HAS_PANDERA:
    _RAW_SCHEMA = pa.DataFrameSchema(
        columns={
            "arxiv_id": pa.Column(str, nullable=False),
            "title": pa.Column(str, nullable=False),
            "abstract": pa.Column(str, nullable=False),
            "submitted_at": pa.Column(pa.DateTime, nullable=False, coerce=True),
            "primary_category": pa.Column(
                str,
                nullable=False,
                checks=pa.Check(lambda s: s.str.len() > 0, element_wise=False,
                                error="primary_category must not be empty"),
            ),
        },
        strict=False,  # allow extra columns
        name="raw_manifest",
    )

    _PROCESSED_SCHEMA = pa.DataFrameSchema(
        columns={
            "arxiv_id": pa.Column(str, nullable=False, unique=True),
            "title": pa.Column(str, nullable=False),
            "abstract": pa.Column(str, nullable=False),
            "submitted_at": pa.Column(pa.DateTime, nullable=False, coerce=True),
            "primary_category": pa.Column(str, nullable=False),
            "split": pa.Column(
                str,
                nullable=False,
                checks=pa.Check.isin(["train", "val", "test"]),
            ),
        },
        strict=False,
        name="processed_manifest",
    )
else:
    _RAW_SCHEMA = None  # type: ignore[assignment]
    _PROCESSED_SCHEMA = None  # type: ignore[assignment]


# Individual checks (work without pandera on plain dicts)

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
    # Return warnings, not hard errors (taxonomy evolves)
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


# Pandera-based schema validation helpers


def _validate_with_schema(
    records: list[dict[str, Any]], schema: Any, stage: str
) -> list[str]:
    """Run a pandera schema on *records*; return error strings."""
    if not _HAS_PANDERA or schema is None:
        return []
    try:
        import pandas as pd  # noqa: PLC0415

        df = pd.DataFrame(records)
        schema.validate(df, lazy=True)
        return []
    except Exception as exc:
        return [f"Pandera schema validation ({stage}): {exc}"]


# High-level validators

def validate_raw(
    records: list[dict[str, Any]],
    taxonomy_categories: set[str] | None = None,
) -> list[str]:
    """Run all checks on a raw manifest.

    Returns a (possibly empty) list of error/warning strings.
    """
    errors: list[str] = []
    errors.extend(_validate_with_schema(records, _RAW_SCHEMA, "raw"))
    if taxonomy_categories:
        errors.extend(check_categories_in_taxonomy(records, taxonomy_categories))
    return errors


def validate_processed(
    records: list[dict[str, Any]],
    expected_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    taxonomy_categories: set[str] | None = None,
    date_window: tuple[str | None, str | None] = (None, None),
    cleaning_report_path: Path | None = None,
    min_classes_per_split: int = 2,
    max_cleaning_removal_rate: float = 0.30,
) -> list[str]:
    """Run all checks on a processed (split) manifest.

    Returns a list of error strings.  Non-empty list means the quality gate
    should fail the Airflow task.
    """
    errors: list[str] = []

    # Schema
    errors.extend(_validate_with_schema(records, _PROCESSED_SCHEMA, "processed"))

    # Unique IDs (no leakage)
    errors.extend(check_unique_ids(records))

    # Text-hash leakage
    errors.extend(check_text_hash_leakage(records))

    # Split ratios
    errors.extend(check_split_ratios(records, expected_ratios))

    # Min classes per split
    errors.extend(check_min_classes_per_split(records, min_classes_per_split))

    # Date window
    errors.extend(check_dates_in_window(records, *date_window))

    # Taxonomy
    if taxonomy_categories:
        errors.extend(check_categories_in_taxonomy(records, taxonomy_categories))

    # Cleaning funnel ratio
    if cleaning_report_path is not None and cleaning_report_path.exists():
        with cleaning_report_path.open(encoding="utf-8") as fh:
            cr = json.load(fh)
        errors.extend(
            check_cleaning_funnel_ratio(cr, max_removal_rate=max_cleaning_removal_rate)
        )

    return errors


# CLI entry-point helper (used by cli.py)

def run_validation_cli(
    stage: str,
    records: list[dict[str, Any]],
    **kwargs: Any,
) -> int:
    """Run validation and print results.  Returns 0 on success, 1 on failure."""
    if stage == "raw":
        errors = validate_raw(records, **kwargs)
    elif stage == "processed":
        errors = validate_processed(records, **kwargs)
    else:
        logger.error("Unknown validation stage: %r", stage)
        return 1

    if errors:
        for msg in errors:
            logger.error("Validation error: %s", msg)
        logger.error("%d validation error(s) found for stage %r", len(errors), stage)
        return 1

    logger.info("Validation passed for stage %r (%d records)", stage, len(records))
    return 0
