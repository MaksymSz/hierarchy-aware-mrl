"""Config loading helper for :class:`.normalizer.CategoryNormalizer`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from arxiv_mrl.data.categories.maps import ALIAS_MAP


def load_categories_config(raw: dict[str, Any], root: Path) -> dict[str, Any]:
    """Parse the ``categories:`` YAML block and return a kwargs dict for `CategoryNormalizer`."""
    legacy_path_str = raw.get("legacy_map", "data/interim/legacy_categories.json")
    legacy_path = root / legacy_path_str if legacy_path_str else None
    return {
        "alias_map": ALIAS_MAP if raw.get("resolve_aliases", True) else {},
        "legacy_map_path": legacy_path,
        "min_support_train": int(raw.get("min_support_train", 50)),
        "rare_policy": str(raw.get("rare_policy", "merge_to_parent")),
    }
