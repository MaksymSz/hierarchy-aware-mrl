"""Top-level preprocessing orchestrator (``preprocess()``), used by the CLI."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import pandas as pd

from arxiv_mrl.data.class_weights import compute_class_weights, save_class_weights
from arxiv_mrl.data.fingerprint import (
    artifact_exists,
    fingerprint,
    get_git_sha,
    write_meta,
)
from arxiv_mrl.data.preprocessing.clean_step import _clean_raw_records
from arxiv_mrl.data.preprocessing.config import _build_category_normalizer, _load_preprocessing_config
from arxiv_mrl.data.preprocessing.dedup import deduplicate_records
from arxiv_mrl.data.preprocessing.io import _load_manifest_records
from arxiv_mrl.data.preprocessing.labels import fit_label_maps
from arxiv_mrl.data.preprocessing.split import (
    _apply_rare_class_policy,
    drop_unknown_categories,
    split_records,
)
from arxiv_mrl.data.preprocessing.views import build_views
from arxiv_mrl.data.preprocessing.vocab import fit_vocabulary
from arxiv_mrl.data.taxonomy import Taxonomy
from arxiv_mrl.utils.config import DataConfig

logger = logging.getLogger(__name__)


def preprocess(
    config: DataConfig,
    root: Path,
    step: str = "all",
    seed: int = 42,
) -> Path:
    """Return processed manifest after deduplication, splitting, vocabulary and label maps.

    Step can be 'all', 'dedup', 'split', 'vocab', or 'labels'.
    """
    random.seed(seed)
    raw_dir = root / config.raw_dir
    interim_dir = root / config.interim_dir
    processed_dir = root / config.processed_dir
    taxonomy_path = root / config.taxonomy_file

    raw_manifest_path = raw_dir / "manifest.jsonl"
    dedup_manifest_path = interim_dir / "deduplicated_manifest.jsonl"
    processed_pkl = processed_dir / "manifest.pkl"
    processed_jsonl = processed_dir / "manifest.jsonl"
    vocab_path = processed_dir / "vocabulary.txt"
    label_maps_path = processed_dir / "label_maps.json"

    interim_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    def _ensure_dedup() -> list[dict[str, Any]]:
        fp = fingerprint([raw_manifest_path], config)
        if artifact_exists(interim_dir / "dedup", fp):
            logger.info("Dedup cache hit (fp=%s); loading from disk.", fp)
            return _load_manifest_records(dedup_manifest_path)
        records = _load_manifest_records(raw_manifest_path)
        deduped = deduplicate_records(records)
        with dedup_manifest_path.open("w", encoding="utf-8") as mf:
            for item in deduped:
                mf.write(json.dumps(item) + "\n")
        write_meta(
            interim_dir / "dedup",
            fp,
            git_sha=get_git_sha(root),
            config=config,
            extra={"input_rows": len(records), "output_rows": len(deduped)},
        )
        return deduped

    def _ensure_split() -> pd.DataFrame:
        fp = fingerprint([dedup_manifest_path, taxonomy_path], config)
        if artifact_exists(processed_dir / "split", fp):
            logger.info("[A3] Split cache hit (fp=%s); loading from disk.", fp)
            loaded_df: pd.DataFrame = pd.read_pickle(processed_pkl)
            return loaded_df
        deduped = _ensure_dedup()
        if not taxonomy_path.exists():
            raise FileNotFoundError(
                f"Taxonomy artifact missing at {taxonomy_path}. Run scripts/create_taxonomy.py first."
            )
        tax = Taxonomy.from_json(taxonomy_path)

        normalizer = _build_category_normalizer(root)
        # Resolve alias/legacy codes *before* the taxonomy-validity filter, so
        # legacy (e.g. ``cmp-lg``) or alias (e.g. ``math.IT``) codes aren't
        # wrongly dropped as "unknown".
        deduped = normalizer.normalize(deduped)

        df = split_records(drop_unknown_categories(deduped, tax), config.split_ratios, tax)
        df = _apply_rare_class_policy(df, normalizer, tax, processed_dir)
        df.to_pickle(processed_pkl)
        df[["arxiv_id", "split_chrono", "split_random"]].to_parquet(
            processed_dir / "splits.parquet", index=False
        )
        with processed_jsonl.open("w", encoding="utf-8") as f:
            for _, row in df.iterrows():
                f.write(json.dumps(row.to_dict()) + "\n")
        write_meta(
            processed_dir / "split",
            fp,
            git_sha=get_git_sha(root),
            config=config,
            extra={"row_counts": df["split"].value_counts().to_dict()},
        )
        return df

    if step == "clean":
        records = _load_manifest_records(raw_manifest_path)
        cleaned, _ = _clean_raw_records(records, root, processed_dir / "cleaning_report.json")
        clean_manifest_path = interim_dir / "cleaned_manifest.jsonl"
        with clean_manifest_path.open("w", encoding="utf-8") as mf:
            for item in cleaned:
                mf.write(json.dumps(item) + "\n")
        return clean_manifest_path

    elif step == "dedup":
        records = _load_manifest_records(raw_manifest_path)
        deduped = deduplicate_records(records)
        with dedup_manifest_path.open("w", encoding="utf-8") as mf:
            for item in deduped:
                mf.write(json.dumps(item) + "\n")
        return dedup_manifest_path

    elif step == "split":
        df = _ensure_split()
        return processed_jsonl

    elif step == "vocab":
        df = _ensure_split()
        fit_vocabulary(df, config.min_token_frequency, vocab_path)
        return vocab_path

    elif step == "labels":
        df = _ensure_split()
        if not taxonomy_path.exists():
            raise FileNotFoundError(f"Taxonomy artifact missing at {taxonomy_path}")
        tax = Taxonomy.from_json(taxonomy_path).with_synthetic_other()
        fit_label_maps(df, tax, label_maps_path)
        return label_maps_path

    elif step == "weights":
        df = _ensure_split()
        pre_cfg = _load_preprocessing_config(root)
        imb_cfg = pre_cfg.get("imbalance", {})
        method = imb_cfg.get("class_weight", "effective_number")
        beta = float(imb_cfg.get("effective_number_beta", 0.999))
        weights_records: list[dict[str, Any]] = [
            {str(k): v for k, v in r.items()} for r in df.to_dict("records")
        ]
        weights_data = compute_class_weights(weights_records, method=method, beta=beta)
        weights_path = processed_dir / "class_weights.json"
        save_class_weights(weights_data, weights_path)
        return weights_path

    elif step == "views":
        df = _ensure_split()
        build_views(df, root, processed_dir)
        return processed_dir / "views"

    elif step == "tensors":
        from arxiv_mrl.data.dataset import build_tensor_cache

        df = _ensure_split()
        if not vocab_path.exists():
            fit_vocabulary(df, config.min_token_frequency, vocab_path)
        if not label_maps_path.exists():
            if not taxonomy_path.exists():
                raise FileNotFoundError(f"Taxonomy artifact missing at {taxonomy_path}")
            tax = Taxonomy.from_json(taxonomy_path).with_synthetic_other()
            fit_label_maps(df, tax, label_maps_path)
        build_tensor_cache(config, root)
        return processed_dir / "tensors"

    elif step == "all":
        df = _ensure_split()

        fit_vocabulary(df, config.min_token_frequency, vocab_path)

        if not taxonomy_path.exists():
            raise FileNotFoundError(f"Taxonomy artifact missing at {taxonomy_path}")
        tax = Taxonomy.from_json(taxonomy_path).with_synthetic_other()
        fit_label_maps(df, tax, label_maps_path)

        pre_cfg = _load_preprocessing_config(root)
        imb_cfg = pre_cfg.get("imbalance", {})
        method = imb_cfg.get("class_weight", "effective_number")
        beta = float(imb_cfg.get("effective_number_beta", 0.999))
        all_weights_records: list[dict[str, Any]] = [
            {str(k): v for k, v in r.items()} for r in df.to_dict("records")
        ]
        weights_data = compute_class_weights(all_weights_records, method=method, beta=beta)
        save_class_weights(weights_data, processed_dir / "class_weights.json")

        from arxiv_mrl.data.dataset import build_tensor_cache

        build_tensor_cache(config, root)

        build_views(df, root, processed_dir)

        return processed_jsonl

    else:
        raise ValueError(f"Unknown preprocessing step: {step!r}")
