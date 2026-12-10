"""One timestamped folder per pipeline run: ``outputs/<run_id>/{eda,benchmark}``."""

import re
from datetime import UTC, datetime
from pathlib import Path

from arxiv_mrl.utils.config import safe_name

_STAMP = re.compile(r"\d{8}T\d{6}")


def new_run_id() -> str:
    return f"{datetime.now(UTC):%Y%m%dT%H%M%S}"


def resolve_run_id(root: Path, output_dir: str, requested: str | None = None) -> str:
    """Pick the run folder name.

    ``requested`` wins (``"new"`` forces a fresh timestamp); otherwise the newest existing
    ``<timestamp>`` folder is reused so the stages of one run share it, and a first run
    creates a new one.
    """
    if requested == "new":
        return new_run_id()
    if requested:
        return safe_name(requested)
    base = root / output_dir
    existing = sorted(p.name for p in base.glob("*") if p.is_dir() and _STAMP.fullmatch(p.name))
    return existing[-1] if existing else new_run_id()
