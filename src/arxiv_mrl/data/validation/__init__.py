"""Data validation and quality gate using pandera.

Provides pandera schemas for:
* Raw manifest: types, non-null, date format, category non-empty.
* Processed manifest: types, non-null, unique IDs, dates inside window, split ratios.
* Leakage checks: no canonical ID or text hash in two splits.
* Split audit: minimum classes per split, correct ratio tolerance (±2% of config).
* Cleaning funnel guard: fail if > 30% of records were removed (likely a bug).

CLI: ``arxiv-mrl validate-data --stage raw|processed``

Submodules:
* :mod:`.schemas` — pandera schema definitions.
* :mod:`.checks` — individual checks over plain dict records.
* :mod:`.validators` — ``validate_raw``/``validate_processed`` combining the above.
* :mod:`.runner` — ``run_validation_cli`` entry point used by ``cli.py``.
"""

from __future__ import annotations

from arxiv_mrl.data.validation.checks import (
    check_categories_in_taxonomy,
    check_cleaning_funnel_ratio,
    check_dates_in_window,
    check_min_classes_per_split,
    check_split_ratios,
    check_text_hash_leakage,
    check_unique_ids,
)
from arxiv_mrl.data.validation.errors import ValidationError
from arxiv_mrl.data.validation.runner import run_validation_cli
from arxiv_mrl.data.validation.validators import validate_processed, validate_raw

__all__ = [
    "ValidationError",
    "check_categories_in_taxonomy",
    "check_cleaning_funnel_ratio",
    "check_dates_in_window",
    "check_min_classes_per_split",
    "check_split_ratios",
    "check_text_hash_leakage",
    "check_unique_ids",
    "run_validation_cli",
    "validate_processed",
    "validate_raw",
]
