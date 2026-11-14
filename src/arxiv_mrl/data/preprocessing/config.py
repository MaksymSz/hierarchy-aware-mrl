"""YAML config loading helpers for the preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from arxiv_mrl.data.categories import CategoryNormalizer, load_categories_config


def _load_preprocessing_config(root: Path) -> dict[str, Any]:
    path = root / "configs" / "preprocessing.yaml"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
        return data if isinstance(data, dict) else {}


def _build_category_normalizer(root: Path) -> CategoryNormalizer:
    """Build a :class:`CategoryNormalizer` from the ``categories:`` block in
    ``configs/preprocessing.yaml`` (see :func:`load_categories_config`)."""
    pre_cfg = _load_preprocessing_config(root)
    cat_cfg = load_categories_config(pre_cfg.get("categories", {}), root)
    return CategoryNormalizer(**cat_cfg)
