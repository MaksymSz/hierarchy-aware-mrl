"""Category normalization and rare-class policy.

Handles:
* Alias pairs (same concept, two codes) — canonical side is the *second* listed.
* Legacy archive codes → modern equivalents.
* Un-subdivided archive labels (``astro-ph``, ``cond-mat`` without subcategory).
* Rare-class policy on the train split: merge_to_parent | drop | keep.
* Unseen-in-train categories: report and exclude from category metrics.

References
----------
Alias pairs verified against https://arxiv.org/category_taxonomy.
Legacy map sourced from https://info.arxiv.org/help/prep.html and the
official taxonomy at https://arxiv.org/category_taxonomy.

Submodules:
* :mod:`.maps` — built-in ``ALIAS_MAP`` / ``LEGACY_MAP`` / bare-archive set.
* :mod:`.normalize` — single-code and per-record normalization helpers.
* :mod:`.rare_class` — rare-class remapping and unseen-category reporting.
* :mod:`.normalizer` — ``CategoryNormalizer`` orchestrator.
* :mod:`.config` — YAML config → ``CategoryNormalizer`` kwargs.
"""

from __future__ import annotations

from arxiv_mrl.data.categories.config import load_categories_config
from arxiv_mrl.data.categories.maps import _BARE_ARCHIVES, ALIAS_MAP, LEGACY_MAP
from arxiv_mrl.data.categories.normalize import (
    is_bare_archive,
    normalize_category,
    normalize_record_categories,
)
from arxiv_mrl.data.categories.normalizer import CategoryNormalizer
from arxiv_mrl.data.categories.rare_class import (
    _parent,
    apply_rare_class_policy,
    report_unseen_categories,
    synthetic_other_categories,
)

__all__ = [
    "_BARE_ARCHIVES",
    "_parent",
    "ALIAS_MAP",
    "LEGACY_MAP",
    "CategoryNormalizer",
    "apply_rare_class_policy",
    "is_bare_archive",
    "load_categories_config",
    "normalize_category",
    "normalize_record_categories",
    "report_unseen_categories",
    "synthetic_other_categories",
]
