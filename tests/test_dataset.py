import shutil
from datetime import date
from pathlib import Path

import pytest
import torch

from arxiv_mrl.data.dataset import (
    PaperDataset,
    PaperRecord,
    build_tensor_cache,
    collate_fn,
    load_pos_vocabulary,
    load_vocabulary,
)
from arxiv_mrl.data.taxonomy import Taxonomy, TaxonomyNode
from arxiv_mrl.utils.config import load_config


@pytest.fixture
def test_taxonomy() -> Taxonomy:
    return Taxonomy(
        [
            TaxonomyNode("g:cs", "group", None),
            TaxonomyNode("g:physics", "group", None),
            TaxonomyNode("a:astro-ph", "archive", "g:physics"),
            TaxonomyNode("cs.LG", "category", "g:cs"),
            TaxonomyNode("astro-ph.CO", "category", "a:astro-ph"),
        ]
    )


@pytest.fixture
def sample_records() -> list[PaperRecord]:
    return [
        PaperRecord(
            arxiv_id="2301.00001",
            title="Deep Neural Networks",
            abstract="We investigate deep learning representations for text mining.",
            submitted_at=date(2023, 1, 1),
            primary_category="cs.LG",
            categories=("cs.LG",),
        ),
        PaperRecord(
            arxiv_id="2301.00002",
            title="Cosmological Astrophysics Observations",
            abstract="Study of galactic evolution and dark matter observations.",
            submitted_at=date(2023, 1, 2),
            primary_category="astro-ph.CO",
            categories=("astro-ph.CO",),
        ),
    ]


def test_paper_dataset_direct_encoding(
    test_taxonomy: Taxonomy, sample_records: list[PaperRecord]
) -> None:
    vocabulary = {"<pad>": 0, "<unk>": 1, "Deep": 2, "Neural": 3, "Networks": 4}
    label_maps = {
        "group": {"g:cs": 0, "g:physics": 1},
        "archive": {"a:astro-ph": 0},
        "category": {"cs.LG": 0, "astro-ph.CO": 1},
    }
    pos_vocab = {"NN": 0, "JJ": 1, "VB": 2}

    ds = PaperDataset(
        sample_records,
        vocabulary=vocabulary,
        label_maps=label_maps,
        taxonomy=test_taxonomy,
        max_tokens=10,
        pos_vocabulary=pos_vocab,
    )
    assert len(ds) == 2

    item0 = ds[0]
    assert isinstance(item0["token_ids"], torch.Tensor)
    assert isinstance(item0["attention_mask"], torch.Tensor)
    assert len(item0["token_ids"]) == len(item0["attention_mask"])
    assert item0["targets"]["group"].item() == 0
    assert item0["target_mask"]["group"].item() is True

    assert item0["target_mask"]["archive"].item() is False
    assert item0["targets"]["category"].item() == 0
    assert item0["target_mask"]["category"].item() is True
    assert item0["pos_bow"].shape == (3,)

    item1 = ds[1]
    assert item1["targets"]["group"].item() == 1
    assert item1["target_mask"]["group"].item() is True
    assert item1["targets"]["archive"].item() == 0
    assert item1["target_mask"]["archive"].item() is True
    assert item1["targets"]["category"].item() == 1
    assert item1["target_mask"]["category"].item() is True

    with pytest.raises(IndexError):
        _ = ds[2]


def test_collate_fn_shapes_and_padding(
    test_taxonomy: Taxonomy, sample_records: list[PaperRecord]
) -> None:
    vocabulary = {"<pad>": 0, "<unk>": 1, "Deep": 2}
    label_maps = {
        "group": {"g:cs": 0, "g:physics": 1},
        "archive": {"a:astro-ph": 0},
        "category": {"cs.LG": 0, "astro-ph.CO": 1},
    }
    pos_vocab = {"NN": 0, "JJ": 1}

    ds = PaperDataset(
        sample_records,
        vocabulary=vocabulary,
        label_maps=label_maps,
        taxonomy=test_taxonomy,
        max_tokens=15,
        pos_vocabulary=pos_vocab,
    )

    batch = collate_fn([ds[0], ds[1]])
    assert batch["token_ids"].ndim == 2
    assert batch["token_ids"].shape[0] == 2
    assert batch["attention_mask"].shape == batch["token_ids"].shape
    assert batch["pos_bow"].shape == (2, 2)

    for lvl in ("group", "archive", "category"):
        assert batch["targets"][lvl].shape == (2,)
        assert batch["target_mask"][lvl].shape == (2,)

    # Empty batch raises ValueError
    with pytest.raises(ValueError, match="Cannot collate empty batch"):
        collate_fn([])


def test_build_tensor_cache_and_cached_loading(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    shutil.copytree(repo_root / "configs", tmp_path / "configs")
    shutil.copytree(repo_root / "data" / "interim", tmp_path / "data" / "interim")

    # Run preprocessing steps to produce manifest.pkl, vocabulary.txt, label_maps.json
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_manifest = raw_dir / "manifest.jsonl"

    import json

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
        for i in range(6)
    ]
    with raw_manifest.open("w", encoding="utf-8") as f:
        for r in sample_records:
            f.write(json.dumps(r) + "\n")

    cfg = load_config(tmp_path, "baseline").data
    from arxiv_mrl.data.preprocessing import preprocess

    preprocess(cfg, tmp_path, step="dedup")
    preprocess(cfg, tmp_path, step="split")
    preprocess(cfg, tmp_path, step="vocab")
    preprocess(cfg, tmp_path, step="labels")

    counts = build_tensor_cache(cfg, tmp_path)
    assert counts["train"] > 0
    assert (tmp_path / "data" / "processed" / "pos_vocabulary.txt").exists()
    assert (tmp_path / "data" / "processed" / "tensors" / "train" / "0.pt").exists()

    pos_vocab = load_pos_vocabulary(tmp_path / "data" / "processed" / "pos_vocabulary.txt")
    vocab = load_vocabulary(tmp_path / "data" / "processed" / "vocabulary.txt")
    label_maps = json.loads(
        (tmp_path / "data" / "processed" / "label_maps.json").read_text(encoding="utf-8")
    )
    taxonomy = Taxonomy.from_json(tmp_path / cfg.taxonomy_file)

    cached_ds = PaperDataset(
        records=[PaperRecord("2301.00000", "Title", "Abstract", date.today(), "cs.LG", ("cs.LG",))],
        vocabulary=vocab,
        label_maps=label_maps,
        taxonomy=taxonomy,
        max_tokens=cfg.max_tokens,
        tensor_cache_dir=tmp_path / "data" / "processed" / "tensors" / "train",
        pos_vocabulary=pos_vocab,
    )
    cached_item = cached_ds[0]
    assert isinstance(cached_item["token_ids"], torch.Tensor)
    assert isinstance(cached_item["pos_bow"], torch.Tensor)
