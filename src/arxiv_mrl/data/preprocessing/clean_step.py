"""Raw-record cleaning step (wraps :mod:`arxiv_mrl.data.cleaning`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from arxiv_mrl.data.cleaning import Cleaner, CleaningConfig
from arxiv_mrl.data.preprocessing.config import _load_preprocessing_config


def _clean_raw_records(
    raw_records: list[dict[str, Any]],
    root: Path,
    output_report_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pre_cfg = _load_preprocessing_config(root)
    if "cleaning" in pre_cfg:
        c_kwargs = pre_cfg["cleaning"]
        c_cfg = CleaningConfig(**c_kwargs)
    else:
        c_cfg = CleaningConfig()
    cleaner = Cleaner(c_cfg)
    cleaned = cleaner.run(raw_records)
    cleaner.save_report(output_report_path)
    return cleaned, cleaner.report()
