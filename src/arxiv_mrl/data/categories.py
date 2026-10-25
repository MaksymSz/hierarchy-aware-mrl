"""Category normalization and rare-class policy.

Handles:
* Alias pairs (same concept, two codes) — canonical side is the *second* listed.
* Legacy archive codes → modern equivalents.
* Un-subdivided archive labels (``astro-ph``, ``cond-mat`` without subcategory).
* Rare-class policy on the train split: merge_to_parent | drop | keep.
* Unseen-in-train categories: report and exclude from category metrics.

References
----------
Alias pairs verified against https://arxiv.org/help/cross_listing (retrieved 2024).
Legacy map sourced from https://arxiv.org/help/prep#subj (retrieved 2024) and the
official taxonomy at https://arxiv.org/category_taxonomy.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Built-in alias map  (non-canonical → canonical)
# Source: https://arxiv.org/help/cross_listing (2024-01)

ALIAS_MAP: dict[str, str] = {
    # Mathematics / CS aliases
    "math.IT": "cs.IT",
    "cs.NA": "math.NA",
    "cs.SY": "eess.SY",
    "eess.SY": "eess.SY",  # canonical
    "math.ST": "stat.TH",
    "math.MP": "math-ph",
    "econ.GN": "econ.GN",  # canonical
}

# Built-in legacy archive map  (old code → modern equivalent)
# Source: https://arxiv.org/help/prep#subj (2024-01)

LEGACY_MAP: dict[str, str] = {
    # math sub-disciplines
    "alg-geom": "math.AG",
    "dg-ga": "math.DG",
    "funct-an": "math.FA",
    "q-alg": "math.QA",
    # nonlinear science
    "chao-dyn": "nlin.CD",
    "solv-int": "nlin.SI",
    "patt-sol": "nlin.PS",
    "adap-org": "nlin.AO",
    "comp-gas": "nlin.CG",
    # condensed matter / superconductors
    "mtrl-th": "cond-mat.mtrl-sci",
    "supr-con": "cond-mat.supr-con",
    # physics sub-disciplines
    "acc-phys": "physics.acc-ph",
    "ao-sci": "physics.ao-ph",
    "atom-ph": "physics.atom-ph",
    "chem-ph": "physics.chem-ph",
    "bayes-an": "physics.data-an",
    "plasm-ph": "physics.plasm-ph",
    # computer science / language
    "cmp-lg": "cs.CL",
}

# Un-subdivided archive prefixes (pre-split era labels)
_BARE_ARCHIVES = frozenset(
    [
        "astro-ph",
        "cond-mat",
        "gr-qc",
        "hep-ex",
        "hep-lat",
        "hep-ph",
        "hep-th",
        "math-ph",
        "nucl-ex",
        "nucl-th",
        "quant-ph",
    ]
)


# Low-level normalization helpers

def normalize_category(code: str, alias_map: dict[str, str], legacy_map: dict[str, str]) -> str:
    """Normalize a single category code.

    Order of precedence:
    1. Legacy archive mapping (e.g. ``alg-geom`` → ``math.AG``).
    2. Alias mapping (e.g. ``math.IT`` → ``cs.IT``).
    3. Return code unchanged.
    """
    code = code.strip()
    if code in legacy_map:
        return legacy_map[code]
    if code in alias_map:
        return alias_map[code]
    return code


def normalize_record_categories(
    record: dict[str, Any],
    alias_map: dict[str, str],
    legacy_map: dict[str, str],
) -> dict[str, Any]:
    """Normalize ``primary_category`` and ``categories`` in place (returns new dict)."""
    record = dict(record)
    primary = str(record.get("primary_category", ""))
    record["primary_category"] = normalize_category(primary, alias_map, legacy_map)

    cats_raw: tuple[str, ...] | list[str] = record.get("categories", ())
    normalized: list[str] = []
    seen: set[str] = set()
    for c in cats_raw:
        nc = normalize_category(str(c), alias_map, legacy_map)
        if nc and nc not in seen:
            normalized.append(nc)
            seen.add(nc)

    record["categories"] = tuple(normalized)
    secondary = [c for c in normalized if c != record["primary_category"]]
    record["secondary_categories"] = tuple(secondary)
    return record


def is_bare_archive(code: str) -> bool:
    """Return True if *code* is an un-subdivided archive label.

    These are labels like ``astro-ph`` (without a subcategory suffix like
    ``astro-ph.GA``) that were used before arXiv split the archive in 2009.
    """
    return code in _BARE_ARCHIVES


# Rare-class policy

def _parent(code: str) -> str:
    """Return the archive/group parent of *code*.

    * ``cs.LG`` → ``cs``
    * ``astro-ph.GA`` → ``astro-ph``
    * ``math-ph`` → ``math-ph``  (leaf archive — unchanged)
    * ``cs`` → ``cs``  (already at group level)
    """
    if "." in code:
        return code.rsplit(".", 1)[0]
    return code


def apply_rare_class_policy(
    records: list[dict[str, Any]],
    train_category_counts: Counter[str],
    min_support: int,
    policy: str,
    taxonomy_categories: set[str],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Remap or drop categories with fewer than *min_support* train examples.

    Args:
        records: All records (train + val + test).
        train_category_counts: ``Counter`` of primary_category on **train only**.
        min_support: Minimum required occurrences in train.
        policy: One of ``merge_to_parent``, ``drop``, ``keep``.
        taxonomy_categories: Set of valid category codes in the taxonomy.

    Returns:
        (updated_records, remap): updated records and a dict mapping rare codes
        to their replacement (or ``"__drop__"`` for the drop policy).
    """
    rare: set[str] = {
        cat for cat, cnt in train_category_counts.items()
        if cnt < min_support
    }
    remap: dict[str, str] = {}
    if policy == "keep" or not rare:
        return records, remap

    for cat in rare:
        if policy == "merge_to_parent":
            parent = _parent(cat)
            if parent == cat:
                remap[cat] = "__drop__"
            else:
                synthetic = f"{parent}.other"
                remap[cat] = synthetic
        elif policy == "drop":
            remap[cat] = "__drop__"

    updated: list[dict[str, Any]] = []
    dropped = 0
    remapped = 0
    for r in records:
        primary = str(r.get("primary_category", ""))
        replacement = remap.get(primary)
        if replacement == "__drop__":
            dropped += 1
            continue
        if replacement is not None:
            r = dict(r)
            r["primary_category"] = replacement
            remapped += 1
        updated.append(r)

    logger.info(
        "Rare-class policy=%s: %d rare categories, %d records remapped, %d dropped",
        policy,
        len(rare),
        remapped,
        dropped,
    )
    return updated, remap


# Unseen-in-train reporting

def report_unseen_categories(
    records: list[dict[str, Any]],
    train_labels: set[str],
) -> dict[str, dict[str, int]]:
    """Count unseen categories per split and log a warning.

    Returns a dict ``{split: {category: count}}`` for categories not in
    *train_labels*.  These records are NOT dropped but are flagged so that
    evaluation code can exclude them from category-level metrics.
    """
    unseen_by_split: dict[str, Counter[str]] = {}
    for r in records:
        split = str(r.get("split", "unknown"))
        if split == "train":
            continue
        primary = str(r.get("primary_category", ""))
        if primary not in train_labels:
            unseen_by_split.setdefault(split, Counter())[primary] += 1

    report: dict[str, dict[str, int]] = {}
    for split, counter in unseen_by_split.items():
        report[split] = dict(counter.most_common())
        total = sum(counter.values())
        logger.warning(
            "Unseen-in-train categories in %s split: %d records across %d categories",
            split,
            total,
            len(counter),
        )
    return report


# Category normalizer class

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

    def run(
        self,
        records: list[dict[str, Any]],
        taxonomy_categories: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Normalize all records and apply rare-class policy (requires ``split`` field)."""
        # Step 1: normalize aliases / legacy codes
        records = [
            normalize_record_categories(r, self._alias_map, self._legacy_map)
            for r in records
        ]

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


# Config loading helper

def load_categories_config(raw: dict[str, Any], root: Path) -> dict[str, Any]:
    """Parse the ``categories:`` YAML block and return a kwargs dict for
    :class:`CategoryNormalizer`."""
    legacy_path_str = raw.get("legacy_map", "data/interim/legacy_categories.json")
    legacy_path = root / legacy_path_str if legacy_path_str else None
    return {
        "alias_map": ALIAS_MAP if raw.get("resolve_aliases", True) else {},
        "legacy_map_path": legacy_path,
        "min_support_train": int(raw.get("min_support_train", 50)),
        "rare_policy": str(raw.get("rare_policy", "merge_to_parent")),
    }
