"""Preprocessing: two-pass deduplication, chronological splitting, vocabulary, and label maps."""

from collections import Counter
from datetime import date
import hashlib
import json
import logging
from pathlib import Path
import random
from typing import Any

import pandas as pd
from tqdm import tqdm

from arxiv_mrl.data.collector import canonicalize_arxiv_id, clean_text
from arxiv_mrl.data.dataset import PaperRecord, compose_text
from arxiv_mrl.data.fingerprint import (
    artifact_exists,
    fingerprint,
    get_git_sha,
    write_meta,
)
from arxiv_mrl.data.taxonomy import Taxonomy
from arxiv_mrl.utils.config import DataConfig

logger = logging.getLogger(__name__)


def deduplicate_records(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Two-pass deduplication:

    Pass 1: group by canonical ID, keep record with earliest submitted_at.
    Pass 2: group by normalized text hash, keep lowest canonical ID with earliest date.
    """

    # Pass 1: Canonical ID
    by_canonical: dict[str, dict[str, Any]] = {}
    for r in tqdm(records, desc="Deduplication Pass 1 (Canonical ID)"):
        raw_id = str(r["arxiv_id"])
        cid = canonicalize_arxiv_id(raw_id)
        if cid not in by_canonical:
            by_canonical[cid] = r
        else:
            existing = by_canonical[cid]
            if (str(r["submitted_at"]), str(r["arxiv_id"])) < (
                str(existing["submitted_at"]),
                str(existing["arxiv_id"]),
            ):
                by_canonical[cid] = r

    pass1_records = list(by_canonical.values())

    # Pass 2: Normalized text hash
    by_hash: dict[str, dict[str, Any]] = {}
    for r in tqdm(pass1_records, desc="Deduplication Pass 2 (Text Hash)"):
        norm_title = clean_text(str(r.get("title", "")))
        norm_abstract = clean_text(str(r.get("abstract", "")))
        text_signature = f"{norm_title} {norm_abstract}".encode("utf-8")
        h = hashlib.sha256(text_signature).hexdigest()

        cid = canonicalize_arxiv_id(str(r["arxiv_id"]))
        if h not in by_hash:
            by_hash[h] = r
        else:
            existing = by_hash[h]
            existing_cid = canonicalize_arxiv_id(str(existing["arxiv_id"]))
            if (str(r["submitted_at"]), cid) < (str(existing["submitted_at"]), existing_cid):
                by_hash[h] = r

    deduped = sorted(
        by_hash.values(),
        key=lambda r: (str(r["submitted_at"]), canonicalize_arxiv_id(str(r["arxiv_id"]))),
    )
    logger.info(
        "Deduplication complete: %d raw -> %d after pass 1 -> %d after pass 2",
        len(records),
        len(pass1_records),
        len(deduped),
    )
    return deduped


def split_records(
    records: list[dict[str, Any]],
    ratios: tuple[float, ...],
    taxonomy: Taxonomy,
) -> pd.DataFrame:
    """Chronologically split records into train/val/test respecting date boundaries."""
    if not records:
        raise ValueError("Cannot split empty records list")

    sorted_records = sorted(
        records,
        key=lambda r: (str(r["submitted_at"]), canonicalize_arxiv_id(str(r["arxiv_id"]))),
    )

    n = len(sorted_records)
    train_ratio = ratios[0] if len(ratios) > 0 else 0.8
    val_ratio = ratios[1] if len(ratios) > 1 else 0.1

    raw_train_cut = int(n * train_ratio)
    raw_val_cut = int(n * (train_ratio + val_ratio))

    train_cut = raw_train_cut
    if 0 < train_cut < n:
        boundary_date = str(sorted_records[train_cut - 1]["submitted_at"])
        while train_cut < n and str(sorted_records[train_cut]["submitted_at"]) == boundary_date:
            train_cut += 1

    val_cut = max(train_cut, raw_val_cut)
    if train_cut < val_cut < n:
        boundary_date = str(sorted_records[val_cut - 1]["submitted_at"])
        while val_cut < n and str(sorted_records[val_cut]["submitted_at"]) == boundary_date:
            val_cut += 1

    rows: list[dict[str, Any]] = []
    for idx, r in enumerate(tqdm(sorted_records, desc="Enriching & Splitting records")):
        split = "train" if idx < train_cut else ("val" if idx < val_cut else "test")

        submitted = r["submitted_at"]
        if isinstance(submitted, str):
            sub_date = date.fromisoformat(submitted[:10])
        elif isinstance(submitted, date):
            sub_date = submitted
        else:
            sub_date = date.today()

        primary_cat = str(r["primary_category"])
        raw_cats = r.get("categories", [primary_cat])
        if isinstance(raw_cats, (list, tuple)):
            cats = tuple(str(c) for c in raw_cats)
        else:
            cats = (primary_cat,)

        paper = PaperRecord(
            arxiv_id=str(r["arxiv_id"]),
            title=str(r["title"]),
            abstract=str(r["abstract"]),
            submitted_at=sub_date,
            primary_category=primary_cat,
            categories=cats,
        )

        composed = compose_text(paper)
        num_tokens = len(composed.split())
        title_length = len(clean_text(paper.title))

        try:
            category_depth = len(taxonomy.path(primary_cat))
        except (KeyError, ValueError):
            category_depth = 1

        row = dict(r)
        row["submitted_at"] = sub_date.isoformat()
        row["num_tokens"] = num_tokens
        row["title_length"] = title_length
        row["category_depth"] = category_depth
        row["split"] = split
        rows.append(row)

    df = pd.DataFrame(rows)
    logger.info("Split distribution: %s", df["split"].value_counts().to_dict())
    return df


def fit_vocabulary(
    df: pd.DataFrame,
    min_freq: int,
    output_path: Path,
) -> Path:
    """Fit vocabulary strictly on training split and write in standard format."""
    train_df = df[df["split"] == "train"]
    total_counts: Counter[str] = Counter()
    doc_counts: Counter[str] = Counter()

    for _, row in tqdm(
        train_df.iterrows(), total=len(train_df), desc="Fitting vocabulary on train split"
    ):
        paper = PaperRecord(
            arxiv_id=str(row["arxiv_id"]),
            title=str(row["title"]),
            abstract=str(row["abstract"]),
            submitted_at=date.today(),
            primary_category=str(row["primary_category"]),
            categories=(str(row["primary_category"]),),
        )
        composed = compose_text(paper)
        words = composed.split()
        total_counts.update(words)
        doc_counts.update(set(words))

    filtered_words = [
        (w, total_counts[w], doc_counts[w]) for w, c in total_counts.items() if c >= min_freq
    ]
    filtered_words.sort(key=lambda item: (-item[1], item[0]))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write(f"{len(train_df)}\n")
        for word, count, doc_count in filtered_words:
            f.write(f"{word};{count};{doc_count}\n")

    logger.info(
        "Fitted vocabulary with %d tokens (min_freq=%d) -> %s",
        len(filtered_words),
        min_freq,
        output_path,
    )
    return output_path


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


def _load_manifest_records(manifest_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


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
        df = split_records(deduped, config.split_ratios, tax)
        df.to_pickle(processed_pkl)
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

    if step == "dedup":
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
        tax = Taxonomy.from_json(taxonomy_path)
        fit_label_maps(df, tax, label_maps_path)
        return label_maps_path

    elif step == "tensors":
        from arxiv_mrl.data.dataset import build_tensor_cache

        df = _ensure_split()
        if not vocab_path.exists():
            fit_vocabulary(df, config.min_token_frequency, vocab_path)
        if not label_maps_path.exists():
            if not taxonomy_path.exists():
                raise FileNotFoundError(f"Taxonomy artifact missing at {taxonomy_path}")
            tax = Taxonomy.from_json(taxonomy_path)
            fit_label_maps(df, tax, label_maps_path)
        build_tensor_cache(config, root)
        return processed_dir / "tensors"

    elif step == "all":
        records = _load_manifest_records(raw_manifest_path)
        deduped = deduplicate_records(records)
        with dedup_manifest_path.open("w", encoding="utf-8") as mf:
            for item in deduped:
                mf.write(json.dumps(item) + "\n")

        if not taxonomy_path.exists():
            raise FileNotFoundError(
                f"Taxonomy artifact missing at {taxonomy_path}. Run scripts/create_taxonomy.py first."
            )
        tax = Taxonomy.from_json(taxonomy_path)
        df = split_records(deduped, config.split_ratios, tax)
        df.to_pickle(processed_pkl)
        with processed_jsonl.open("w", encoding="utf-8") as f:
            for _, row in df.iterrows():
                f.write(json.dumps(row.to_dict()) + "\n")

        fit_vocabulary(df, config.min_token_frequency, vocab_path)

        fit_label_maps(df, tax, label_maps_path)

        from arxiv_mrl.data.dataset import build_tensor_cache

        build_tensor_cache(config, root)

        return processed_jsonl

    else:
        raise ValueError(f"Unknown preprocessing step: {step!r}")
