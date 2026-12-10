"""High-level validators combining schema + individual checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from arxiv_mrl.data.validation.checks import (
    check_categories_in_taxonomy,
    check_cleaning_funnel_ratio,
    check_dates_in_window,
    check_min_classes_per_split,
    check_split_ratios,
    check_text_hash_leakage,
    check_unique_ids,
)
from arxiv_mrl.data.validation.schemas import PROCESSED_SCHEMA, RAW_SCHEMA, validate_with_schema


def validate_raw(
    records: list[dict[str, Any]],
    taxonomy_categories: set[str] | None = None,
) -> list[str]:
    """Run all checks on a raw manifest.

    Returns a (possibly empty) list of error/warning strings.
    """
    errors: list[str] = []
    errors.extend(validate_with_schema(records, RAW_SCHEMA, "raw"))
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
    errors.extend(validate_with_schema(records, PROCESSED_SCHEMA, "processed"))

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
