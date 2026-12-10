"""Label map extraction (group/archive/category -> integer id)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from arxiv_mrl.data.taxonomy import Taxonomy

logger = logging.getLogger(__name__)


def fit_label_maps(
    df: pd.DataFrame,
    taxonomy: Taxonomy,
    output_path: Path,
) -> Path:
    """Extract taxonomy paths for training classes and map level IDs to integers."""
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    groups: set[str] = set()
    archives: set[str] = set()
    categories: set[str] = set()

    for cat in train_df["primary_category"].unique():
        cat_str = str(cat)
        try:
            path = taxonomy.path(cat_str)
            groups.add(path[0])
            if len(path) == 3:
                archives.add(path[1])
                categories.add(path[2])
            elif len(path) == 2:
                categories.add(path[1])
        except (KeyError, ValueError):
            categories.add(cat_str)

    train_cats = set(train_df["primary_category"].unique())
    for split_name, split_df in (("val", val_df), ("test", test_df)):
        split_cats = set(split_df["primary_category"].unique())
        unseen = split_cats - train_cats
        if unseen:
            logger.warning(
                "Unseen primary categories in %s split (not present in train): %s",
                split_name,
                sorted(unseen),
            )

    label_maps = {
        "group": {k: i for i, k in enumerate(sorted(groups))},
        "archive": {k: i for i, k in enumerate(sorted(archives))},
        "category": {k: i for i, k in enumerate(sorted(categories))},
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(label_maps, indent=2), encoding="utf-8")
    logger.info(
        "Saved label maps: %d groups, %d archives, %d categories -> %s",
        len(label_maps["group"]),
        len(label_maps["archive"]),
        len(label_maps["category"]),
        output_path,
    )
    return output_path
