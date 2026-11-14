"""Preprocessing: two-pass deduplication, chronological splitting, vocabulary, and label maps.

Submodules:
* :mod:`.io` — manifest JSONL read helper.
* :mod:`.config` — ``preprocessing.yaml`` loading + ``CategoryNormalizer`` construction.
* :mod:`.dedup` — two-pass deduplication.
* :mod:`.clean_step` — raw-record cleaning step (wraps :mod:`arxiv_mrl.data.cleaning`).
* :mod:`.split` — taxonomy filtering, chronological/stratified splitting, rare-class policy.
* :mod:`.vocab` — vocabulary fitting.
* :mod:`.labels` — label-map extraction.
* :mod:`.views` — tokenized text views (parquet).
* :mod:`.pipeline` — top-level ``preprocess()`` orchestrator, used by the CLI.
"""

from __future__ import annotations

from arxiv_mrl.data.dataset import compose_text  # re-exported for backward compatibility
from arxiv_mrl.data.preprocessing.clean_step import _clean_raw_records
from arxiv_mrl.data.preprocessing.config import _build_category_normalizer, _load_preprocessing_config
from arxiv_mrl.data.preprocessing.dedup import deduplicate_records
from arxiv_mrl.data.preprocessing.io import _load_manifest_records
from arxiv_mrl.data.preprocessing.labels import fit_label_maps
from arxiv_mrl.data.preprocessing.pipeline import preprocess
from arxiv_mrl.data.preprocessing.split import (
    _apply_rare_class_policy,
    _extract_domain_partition,
    drop_unknown_categories,
    split_records,
)
from arxiv_mrl.data.preprocessing.views import build_views
from arxiv_mrl.data.preprocessing.vocab import fit_vocabulary

__all__ = [
    "build_views",
    "compose_text",
    "deduplicate_records",
    "drop_unknown_categories",
    "fit_label_maps",
    "fit_vocabulary",
    "preprocess",
    "split_records",
]
