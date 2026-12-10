"""CategoryNormalizer: orchestrates normalization + rare-class policy + reporting."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from arxiv_mrl.data.categories.maps import ALIAS_MAP, LEGACY_MAP
from arxiv_mrl.data.categories.normalize import normalize_record_categories
from arxiv_mrl.data.categories.rare_class import apply_rare_class_policy, report_unseen_categories

logger = logging.getLogger(__name__)


class CategoryNormalizer:
    """Orchestrate category normalization and produce ``label_report.json``."""

    def __init__(
        self,
        alias_map: dict[str, str] | None = None,
        legacy_map_path: Path | None = None,
        min_support_train: int = 50,
        rare_policy: str = "merge_to_parent",
    ) -> None:
        self._alias_map = alias_map or ALIAS_MAP
        self._legacy_map = dict(LEGACY_MAP)
        if legacy_map_path is not None and legacy_map_path.exists():
            with legacy_map_path.open(encoding="utf-8") as fh:
                extra: dict[str, str] = json.load(fh)
            self._legacy_map.update(extra)
        self._min_support_train = min_support_train
        self._rare_policy = rare_policy

    def normalize(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Resolve alias/legacy category codes only (no rare-class policy).

        Safe to call *before* a taxonomy-validity filter (e.g.
        ``drop_unknown_categories``), since legacy/alias codes are not
        taxonomy nodes themselves and would otherwise be wrongly excluded.
        """
        return [
            normalize_record_categories(r, self._alias_map, self._legacy_map)
            for r in records
        ]

    def run(
        self,
        records: list[dict[str, Any]],
        taxonomy_categories: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Normalize all records and apply rare-class policy (requires ``split`` field)."""
        # Step 1: normalize aliases / legacy codes (idempotent if already done)
        records = self.normalize(records)

        # Step 2: rare-class policy (computed from train only)
        train_counts: Counter[str] = Counter(
            str(r["primary_category"])
            for r in records
            if str(r.get("split", "")) == "train"
        )
        records, self._remap = apply_rare_class_policy(
            records,
            train_counts,
            self._min_support_train,
            self._rare_policy,
            taxonomy_categories or set(),
        )

        # Step 3: unseen tracking
        train_labels = {
            str(r["primary_category"])
            for r in records
            if str(r.get("split", "")) == "train"
        }
        self._unseen = report_unseen_categories(records, train_labels)
        self._train_counts_before = train_counts
        return records

    def label_report(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        """Build a per-split class-count report (call *after* :meth:`run`)."""
        before: Counter[str] = self._train_counts_before

        by_split: dict[str, Counter[str]] = {}
        for r in records:
            split = str(r.get("split", "unknown"))
            by_split.setdefault(split, Counter())[str(r["primary_category"])] += 1

        return {
            "train_counts_before_normalization": dict(before.most_common()),
            "counts_after_normalization": {
                split: dict(cnt.most_common()) for split, cnt in by_split.items()
            },
            "remap": getattr(self, "_remap", {}),
            "unseen_categories": getattr(self, "_unseen", {}),
        }

    def save_label_report(self, path: Path, records: list[dict[str, Any]]) -> None:
        """Write :meth:`label_report` to *path*."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(self.label_report(records), fh, indent=2, ensure_ascii=False)
        logger.info("Label report saved to %s", path)
