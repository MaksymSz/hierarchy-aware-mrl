"""Preprocessing: two-pass deduplication, chronological splitting, vocabulary, and label maps."""

import hashlib
import json
import logging
import random
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from tqdm import tqdm

from arxiv_mrl.data.categories import CategoryNormalizer, load_categories_config
from arxiv_mrl.data.class_weights import compute_class_weights, save_class_weights
from arxiv_mrl.data.cleaning import Cleaner, CleaningConfig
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
        text_signature = f"{norm_title} {norm_abstract}".encode()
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


def drop_unknown_categories(
    records: list[dict[str, Any]], taxonomy: Taxonomy
) -> list[dict[str, Any]]:
    """Exclude records whose primary category is not a category node in the taxonomy."""
    kept: list[dict[str, Any]] = []
    dropped: Counter[str] = Counter()
    for r in records:
        primary = str(r.get("primary_category", "")).strip()
        try:
            taxonomy.path(primary)
        except (KeyError, ValueError):
            dropped[primary] += 1
            continue
        kept.append(r)
    if dropped:
        logger.warning(
            "Excluded %d record(s) whose primary category is not in the taxonomy: %s",
            sum(dropped.values()),
            dict(dropped.most_common()),
        )
    return kept


def _extract_domain_partition(record: dict[str, Any], taxonomy: Taxonomy) -> str:
    domain = record.get("domain")
    if domain:
        return str(domain).strip()
    primary = str(record.get("primary_category", "")).strip()
    if primary:
        try:
            path = taxonomy.path(primary)
            grp = path[0]
            if grp.startswith("g:"):
                return grp[2:]
            return grp
        except (KeyError, ValueError):
            pass
        if "." in primary:
            return primary.split(".")[0]
        return primary
    return "default"


def split_records(
    records: list[dict[str, Any]],
    ratios: tuple[float, ...],
    taxonomy: Taxonomy,
    seed: int = 42,
) -> pd.DataFrame:
    """Chronologically split records per domain/group into train/val/test respecting date boundaries."""
    if not records:
        raise ValueError("Cannot split empty records list")

    by_domain: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        dom = _extract_domain_partition(r, taxonomy)
        by_domain.setdefault(dom, []).append(r)

    train_ratio = ratios[0] if len(ratios) > 0 else 0.8
    val_ratio = ratios[1] if len(ratios) > 1 else 0.1

    assigned_records: list[dict[str, Any]] = []

    for dom, dom_records in by_domain.items():
        sorted_dom = sorted(
            dom_records,
            key=lambda r: (str(r["submitted_at"]), canonicalize_arxiv_id(str(r["arxiv_id"]))),
        )
        n_dom = len(sorted_dom)
        raw_train_cut = max(1, int(n_dom * train_ratio)) if n_dom >= 1 and train_ratio > 0 else 0
        raw_val_cut = (
            max(raw_train_cut, int(n_dom * (train_ratio + val_ratio))) if n_dom >= 1 else 0
        )

        train_cut = raw_train_cut
        if 0 < train_cut < n_dom:
            boundary_date = str(sorted_dom[train_cut - 1]["submitted_at"])
            candidate = train_cut
            while candidate < n_dom and str(sorted_dom[candidate]["submitted_at"]) == boundary_date:
                candidate += 1
            if candidate < n_dom:
                train_cut = candidate

        val_cut = max(train_cut, raw_val_cut)
        if train_cut < val_cut < n_dom:
            boundary_date = str(sorted_dom[val_cut - 1]["submitted_at"])
            candidate = val_cut
            while candidate < n_dom and str(sorted_dom[candidate]["submitted_at"]) == boundary_date:
                candidate += 1
            if candidate < n_dom:
                val_cut = candidate

        for idx, r in enumerate(sorted_dom):
            split_chrono = "train" if idx < train_cut else ("val" if idx < val_cut else "test")
            r_copy = dict(r)
            r_copy["split"] = split_chrono
            r_copy["split_chrono"] = split_chrono
            assigned_records.append(r_copy)

    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in assigned_records:
        cat = str(r.get("primary_category", "unknown"))
        by_cat.setdefault(cat, []).append(r)

    random_split_map: dict[str, str] = {}
    for cat, cat_records in by_cat.items():
        shuffled = list(cat_records)
        rng.shuffle(shuffled)
        n_c = len(shuffled)
        c_train = max(1, int(n_c * train_ratio)) if n_c >= 1 and train_ratio > 0 else 0
        c_val = max(c_train, int(n_c * (train_ratio + val_ratio))) if n_c >= 1 else 0
        for idx, r in enumerate(shuffled):
            cid = str(r["arxiv_id"])
            s_rand = "train" if idx < c_train else ("val" if idx < c_val else "test")
            random_split_map[cid] = s_rand

    sorted_records = sorted(
        assigned_records,
        key=lambda r: (str(r["submitted_at"]), canonicalize_arxiv_id(str(r["arxiv_id"]))),
    )

    rows: list[dict[str, Any]] = []
    for r in tqdm(sorted_records, desc="Enriching & Splitting records"):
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
        row["split"] = r["split"]
        row["split_chrono"] = r["split"]
        row["split_random"] = random_split_map.get(str(r["arxiv_id"]), r["split"])
        rows.append(row)

    df = pd.DataFrame(rows)
    logger.info("Split distribution: %s", df["split"].value_counts().to_dict())
    return df


def _apply_rare_class_policy(
    df: pd.DataFrame,
    normalizer: CategoryNormalizer,
    taxonomy: Taxonomy,
    processed_dir: Path,
) -> pd.DataFrame:
    """Apply rare-class remapping + unseen-category tracking (requires ``split`` column).

    Recomputes ``category_depth`` for any row whose ``primary_category`` was
    remapped (e.g. merged to a synthetic ``<parent>.other`` bucket) and writes
    ``label_report.json`` alongside the other processed-data side-car reports.
    """
    records = df.to_dict("records")
    records = normalizer.run(records, taxonomy_categories=taxonomy.categories)

    for r in records:
        try:
            r["category_depth"] = len(taxonomy.path(str(r["primary_category"])))
        except (KeyError, ValueError):
            r["category_depth"] = 1

    normalizer.save_label_report(processed_dir / "label_report.json", records)
    return pd.DataFrame(records)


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


def build_views(
    df: pd.DataFrame,
    root: Path,
    output_dir: Path,
) -> dict[str, Path]:
    """Tokenize abstracts, fit text pipeline on train split, and persist views to parquet."""
    from arxiv_mrl.data.text_pipeline import TextPipeline
    from arxiv_mrl.data.tokenization import TokenizerConfig, tokenize

    pre_cfg = _load_preprocessing_config(root)
    tok_kwargs = pre_cfg.get("tokenizer", {})
    tok_cfg = TokenizerConfig(**tok_kwargs)
    pipe = TextPipeline(pre_cfg)

    records = [dict(r) for r in df.to_dict("records")]
    token_lists = [tokenize(str(r.get("abstract", "")), tok_cfg) for r in records]

    train_indices = [i for i, r in enumerate(records) if r.get("split") == "train"]
    train_tokens = [token_lists[i] for i in train_indices]
    pipe.fit(train_tokens)

    views_batch = pipe.transform_batch(token_lists)

    views_dir = output_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: dict[str, Path] = {}

    ids = [str(r["arxiv_id"]) for r in records]
    splits = [str(r.get("split", "train")) for r in records]

    for view_name, transformed_tokens in views_batch.items():
        v_df = pd.DataFrame(
            {
                "arxiv_id": ids,
                "split": splits,
                "tokens": transformed_tokens,
            }
        )
        v_path = views_dir / f"{view_name}.parquet"
        v_df.to_parquet(v_path, index=False)
        saved_paths[view_name] = v_path

    pipe.save_domain_stopwords(output_dir)

    val_indices = [i for i, r in enumerate(records) if r.get("split") == "val"]
    val_tokens = [token_lists[i] for i in val_indices]
    train_vocab = {tok for doc in train_tokens for tok in doc}
    report = pipe.views_report(val_tokens, train_vocab=train_vocab)
    report_path = output_dir / "views_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return saved_paths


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
        tax = Taxonomy.from_json(taxonomy_path)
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
            tax = Taxonomy.from_json(taxonomy_path)
            fit_label_maps(df, tax, label_maps_path)
        build_tensor_cache(config, root)
        return processed_dir / "tensors"

    elif step == "all":
        df = _ensure_split()

        fit_vocabulary(df, config.min_token_frequency, vocab_path)

        if not taxonomy_path.exists():
            raise FileNotFoundError(f"Taxonomy artifact missing at {taxonomy_path}")
        tax = Taxonomy.from_json(taxonomy_path)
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
