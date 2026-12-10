"""CLI entry-point helper (used by top-level cli.py)."""

from __future__ import annotations

import logging
from typing import Any

from arxiv_mrl.data.validation.validators import validate_processed, validate_raw

logger = logging.getLogger(__name__)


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
