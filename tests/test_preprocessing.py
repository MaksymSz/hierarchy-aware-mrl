import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from arxiv_mrl.data.preprocessing import (
    deduplicate_records,
    drop_unknown_categories,
    fit_label_maps,
    fit_vocabulary,
    preprocess,
    split_records,
)
from arxiv_mrl.data.taxonomy import Taxonomy, TaxonomyNode
from arxiv_mrl.utils.config import load_config


@pytest.fixture
def sample_taxonomy() -> Taxonomy:
    return Taxonomy(
        [
            TaxonomyNode("g:cs", "group", None),
            TaxonomyNode("g:physics", "group", None),
            TaxonomyNode("a:astro-ph", "archive", "g:physics"),
            TaxonomyNode("cs.LG", "category", "g:cs"),
            TaxonomyNode("cs.AI", "category", "g:cs"),
            TaxonomyNode("astro-ph.CO", "category", "a:astro-ph"),
            TaxonomyNode("gr-qc", "category", "g:physics"),
        ]
    )


def test_deduplication_pass1_canonical_id() -> None:
    records = [
        {
            "arxiv_id": "2301.12345v2",
            "title": "Version 2 title",
            "abstract": "Second version abstract",
            "submitted_at": "2023-01-05",
            "primary_category": "cs.LG",
            "categories": ["cs.LG"],
        },
        {
            "arxiv_id": "2301.12345v1",
            "title": "Version 1 title",
            "abstract": "First version abstract",
            "submitted_at": "2023-01-01",
            "primary_category": "cs.LG",
            "categories": ["cs.LG"],
        },
        {
            "arxiv_id": "2301.99999",
            "title": "Unique paper",
            "abstract": "Unique abstract",
            "submitted_at": "2023-01-03",
            "primary_category": "cs.AI",
            "categories": ["cs.AI"],
        },
    ]

    deduped = deduplicate_records(records)
    assert len(deduped) == 2
    kept_ids = {r["arxiv_id"] for r in deduped}
    assert kept_ids == {"2301.12345v1", "2301.99999"}


def test_deduplication_pass2_text_hash() -> None:
    records = [
        {
            "arxiv_id": "2301.00002",
            "title": "Identical Title",
            "abstract": "Identical Abstract",
            "submitted_at": "2023-01-02",
            "primary_category": "cs.LG",
            "categories": ["cs.LG"],
        },
        {
            "arxiv_id": "2301.00001",
            "title": "Identical Title ",
            "abstract": "Identical  Abstract",
            "submitted_at": "2023-01-01",
            "primary_category": "cs.LG",
            "categories": ["cs.LG"],
        },
    ]

    deduped = deduplicate_records(records)
    assert len(deduped) == 1
    assert deduped[0]["arxiv_id"] == "2301.00001"


def test_chronological_split_date_boundaries(sample_taxonomy: Taxonomy) -> None:
    records = [
        {
            "arxiv_id": f"2301.0000{i}",
            "title": f"T{i}",
            "abstract": f"A{i}",
            "submitted_at": date,
            "primary_category": "cs.LG",
            "categories": ["cs.LG"],
        }
        for i, date in enumerate(
            [
                "2023-01-01",
                "2023-01-01",
                "2023-01-02",
                "2023-01-02",
                "2023-01-03",
                "2023-01-03",
                "2023-01-03",
                "2023-01-04",
                "2023-01-05",
                "2023-01-06",
            ]
        )
    ]

    df = split_records(records, (0.6, 0.2, 0.2), sample_taxonomy)
    assert "split" in df.columns
    assert "num_tokens" in df.columns
    assert "title_length" in df.columns
    assert "category_depth" in df.columns

    train_dates = set(df[df["split"] == "train"]["submitted_at"])
    val_dates = set(df[df["split"] == "val"]["submitted_at"])
    test_dates = set(df[df["split"] == "test"]["submitted_at"])

    assert train_dates.isdisjoint(val_dates)
    assert train_dates.isdisjoint(test_dates)
    assert val_dates.isdisjoint(test_dates)

    tie_splits = set(df[df["submitted_at"] == "2023-01-03"]["split"])
    assert len(tie_splits) == 1


def test_per_domain_chronological_splitting(sample_taxonomy: Taxonomy) -> None:
    """When domains have disjoint harvest date windows, each domain still gets 80/10/10
    representation.
    """
    # cs papers harvested exclusively in early 2019
    cs_records = [
        {
            "arxiv_id": f"cs_{i:03d}",
            "title": f"CS Paper {i}",
            "abstract": f"Abstract for cs paper {i}",
            "submitted_at": f"2019-01-{(i % 28) + 1:02d}",
            "primary_category": "cs.LG",
            "categories": ["cs.LG"],
            "domain": "cs",
        }
        for i in range(100)
    ]
    # econ papers harvested exclusively in late 2021
    econ_records = [
        {
            "arxiv_id": f"econ_{i:03d}",
            "title": f"Econ Paper {i}",
            "abstract": f"Abstract for econ paper {i}",
            "submitted_at": f"2021-10-{(i % 28) + 1:02d}",
            "primary_category": "econ.EM",
            "categories": ["econ.EM"],
            "domain": "econ",
        }
        for i in range(100)
    ]
    all_records = cs_records + econ_records

    df = split_records(all_records, (0.8, 0.1, 0.1), sample_taxonomy)

    for dom in ("cs", "econ"):
        sub = df[df["domain"] == dom]
        split_counts = sub["split"].value_counts().to_dict()
        assert split_counts.get("train", 0) == pytest.approx(80, abs=3)
        assert split_counts.get("val", 0) == pytest.approx(10, abs=3)
        assert split_counts.get("test", 0) == pytest.approx(10, abs=3)

        train_max = sub[sub["split"] == "train"]["submitted_at"].max()
        val_min = sub[sub["split"] == "val"]["submitted_at"].min()
        val_max = sub[sub["split"] == "val"]["submitted_at"].max()
        test_min = sub[sub["split"] == "test"]["submitted_at"].min()
        assert train_max <= val_min
        assert val_max <= test_min

    assert "split_chrono" in df.columns
    assert "split_random" in df.columns


def test_vocabulary_and_label_maps(tmp_path: Path, sample_taxonomy: Taxonomy) -> None:
    records = [
        {
            "arxiv_id": "2301.00001",
            "title": "Machine Learning",
            "abstract": "Learning with deep neural networks.",
            "submitted_at": "2023-01-01",
            "primary_category": "cs.LG",
            "categories": ["cs.LG"],
        },
        {
            "arxiv_id": "2301.00002",
            "title": "Deep Learning",
            "abstract": "Deep learning models.",
            "submitted_at": "2023-01-02",
            "primary_category": "astro-ph.CO",
            "categories": ["astro-ph.CO"],
        },
        {
            "arxiv_id": "2301.00003",
            "title": "Rare Subject",
            "abstract": "Test evaluation abstract.",
            "submitted_at": "2023-01-03",
            "primary_category": "gr-qc",
            "categories": ["gr-qc"],
        },
    ]

    df = split_records(records, (0.5, 0.25, 0.25), sample_taxonomy)
    vocab_path = tmp_path / "vocabulary.txt"
    fit_vocabulary(df, min_freq=1, output_path=vocab_path)

    assert vocab_path.exists()
    lines = vocab_path.read_text(encoding="utf-8").splitlines()
    n_docs = int(lines[0])
    train_count = len(df[df["split"] == "train"])
    assert n_docs == train_count

    for line in lines[1:]:
        parts = line.split(";")
        assert len(parts) == 3
        assert int(parts[1]) >= int(parts[2]) >= 1

    label_path = tmp_path / "label_maps.json"
    fit_label_maps(df, sample_taxonomy, output_path=label_path)
    assert label_path.exists()
    maps = json.loads(label_path.read_text(encoding="utf-8"))
    assert "group" in maps and "archive" in maps and "category" in maps
    assert "g:cs" in maps["group"]
    assert "cs.LG" in maps["category"]


def test_end_to_end_modular_preprocess(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    shutil.copytree(repo_root / "configs", tmp_path / "configs")
    shutil.copytree(repo_root / "data" / "interim", tmp_path / "data" / "interim")

    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_manifest = raw_dir / "manifest.jsonl"

    sample_records = [
        {
            "arxiv_id": f"2301.0000{i}v1",
            "title": f"Paper Title {i}",
            "abstract": f"Abstract content for paper number {i}",
            "submitted_at": f"2023-01-0{i + 1}",
            "primary_category": "cs.LG" if i % 2 == 0 else "astro-ph.CO",
            "categories": ["cs.LG"] if i % 2 == 0 else ["astro-ph.CO"],
            "raw_file": f"data/raw/records/2301.0000{i}.json",
            "domain": "cs" if i % 2 == 0 else "physics",
        }
        for i in range(8)
    ]
    with raw_manifest.open("w", encoding="utf-8") as f:
        for r in sample_records:
            f.write(json.dumps(r) + "\n")

    cfg = load_config(tmp_path, "baseline").data

    dedup_path = preprocess(cfg, tmp_path, step="dedup")
    assert dedup_path.exists()

    split_path = preprocess(cfg, tmp_path, step="split")
    assert split_path.exists()
    assert (tmp_path / "data" / "processed" / "manifest.pkl").exists()

    vocab_path = preprocess(cfg, tmp_path, step="vocab")
    assert vocab_path.exists()

    labels_path = preprocess(cfg, tmp_path, step="labels")
    assert labels_path.exists()

    df = pd.read_pickle(tmp_path / "data" / "processed" / "manifest.pkl")
    for col in ("split", "num_tokens", "title_length", "category_depth"):
        assert col in df.columns


def test_drop_unknown_categories_excludes_non_taxonomy_primaries(
    sample_taxonomy: Taxonomy,
) -> None:
    records = [
        {"arxiv_id": "1", "primary_category": "cs.LG"},
        {"arxiv_id": "2", "primary_category": "astro-ph"},  # archive, not a category
        {"arxiv_id": "3", "primary_category": "chem-ph"},  # absent from taxonomy
        {"arxiv_id": "4", "primary_category": "astro-ph.CO"},
    ]
    kept = drop_unknown_categories(records, sample_taxonomy)
    assert [r["arxiv_id"] for r in kept] == ["1", "4"]
