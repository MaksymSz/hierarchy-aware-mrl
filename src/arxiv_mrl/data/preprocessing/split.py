"""Taxonomy filtering, chronological/stratified splitting, and rare-class policy."""

from __future__ import annotations

import logging
import random
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from arxiv_mrl.data.categories import CategoryNormalizer
from arxiv_mrl.data.collector import canonicalize_arxiv_id, clean_text
from arxiv_mrl.data.dataset import PaperRecord, compose_text
from arxiv_mrl.data.taxonomy import Taxonomy

logger = logging.getLogger(__name__)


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
