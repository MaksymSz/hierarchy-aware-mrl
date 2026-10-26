"""Embedding extraction containers and per-width scoring (head vs probe)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from test_training import LABEL_MAPS, NODES, PATHS

from arxiv_mrl.data.taxonomy import Taxonomy
from arxiv_mrl.embeddings.base import Embedder
from arxiv_mrl.evaluation.corpus import LEVELS, SplitLabels
from arxiv_mrl.evaluation.extraction import Extraction, extract_text, save_embeddings
from arxiv_mrl.evaluation.scoring import ScoringContext, score_widths

EMBED_DIM = 16


def _labels(categories: list[int]) -> SplitLabels:
    cat = torch.tensor(categories)
    return SplitLabels(
        targets={
            "group": torch.tensor([PATHS[c][0] for c in categories]),
            "archive": torch.tensor([PATHS[c][1] for c in categories]),
            "category": cat,
        },
        masks={
            "group": torch.ones(len(categories), dtype=torch.bool),
            "archive": torch.tensor([PATHS[c][2] for c in categories]),
            "category": torch.ones(len(categories), dtype=torch.bool),
        },
    )


def _embeddings(categories: list[int], seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    x = 0.01 * torch.randn(len(categories), EMBED_DIM, generator=gen)
    x[torch.arange(len(categories)), 2 * torch.tensor(categories)] += 5.0
    return x


def _extraction(train: list[int], test: list[int]) -> Extraction:
    test_labels = _labels(test)
    cat = test_labels.targets["category"]
    head = {10: {level: test_labels.targets[level] for level in LEVELS}}  # perfect trained heads
    topk = {10: torch.stack([cat, (cat + 1) % 5, (cat + 2) % 5], dim=1)}
    return Extraction(_embeddings(train, 1), _embeddings(test, 2), head, topk, 1.5, "cpu")


def _context(dimensions: tuple[int, ...], levels: tuple[str, ...] = LEVELS) -> ScoringContext:
    return ScoringContext(
        levels=levels,
        dimensions=dimensions,
        id_to_label={lvl: {i: n for n, i in m.items()} for lvl, m in LABEL_MAPS.items()},
        taxonomy=Taxonomy(NODES),
        num_categories=5,
        retrieval_k=(1, 5),
        seed=0,
        probe_c=1.0,
        probe_max_iter=200,
    )


def test_score_widths_uses_heads_where_trained_and_probes_elsewhere() -> None:
    train, test = [i % 5 for i in range(40)], [i % 5 for i in range(10)]
    widths = score_widths(
        _extraction(train, test), _labels(train), _labels(test), _context((10, 16, 32))
    )
    assert set(widths) == {"10", "16"}  # 32 exceeds the 16-d embedding and is skipped
    assert widths["10"]["classifier"] == "head" and widths["16"]["classifier"] == "probe"
    for dim, entry in widths.items():
        assert entry["accuracy"] == pytest.approx(1.0)
        assert entry["macro_f1"] == pytest.approx(1.0)
        assert entry["micro_f1"] == pytest.approx(1.0)
        assert entry["top3_accuracy"] == pytest.approx(1.0)
        assert entry["group_accuracy"] == pytest.approx(1.0)
        assert entry["hierarchical_consistency"] == pytest.approx(1.0)
        assert entry["embedding_bytes_per_paper"] == int(dim) * 4
        assert {"precision@1", "recall@5", "mrr@5"} <= set(entry["retrieval"])
        assert {"group", "category"} <= set(entry["clustering"])
        assert "archive" not in entry["clustering"]  # one valid archive class in the test split


def test_score_widths_probe_without_hierarchy_levels_omits_consistency() -> None:
    train, test = [i % 5 for i in range(40)], [i % 5 for i in range(10)]
    ctx = _context((16,), levels=("category",))
    entry = score_widths(_extraction(train, test), _labels(train), _labels(test), ctx)["16"]
    assert "hierarchical_consistency" not in entry and "group_accuracy" not in entry
    assert entry["accuracy"] == pytest.approx(1.0)


class _FakeEmbedder(Embedder):
    name = "fake"
    family = "classical"

    def __init__(self) -> None:
        self.fitted_on: list[str] = []

    def fit(self, texts: list[str]) -> None:  # type: ignore[override]
        self.fitted_on = list(texts)
        self.dim = 4

    def encode(self, texts: list[str]) -> NDArray[np.float32]:  # type: ignore[override]
        return np.ones((len(texts), 4), dtype=np.float32)


def test_extract_text_fits_on_train_only() -> None:
    embedder = _FakeEmbedder()
    ex = extract_text(embedder, ["a", "b", "c"], ["d", "e"])
    assert embedder.fitted_on == ["a", "b", "c"]
    assert ex.train.shape == (3, 4) and ex.test.shape == (2, 4) and ex.dim == 4
    assert ex.head_preds == {} and ex.head_topk == {}
    assert ex.latency_us_per_paper >= 0.0 and ex.device == "cpu"


def test_save_embeddings_roundtrip(tmp_path: Path) -> None:
    ex = Extraction(torch.ones(3, 4), torch.zeros(2, 4), {}, {}, 0.0, "cpu")
    save_embeddings(ex, tmp_path / "out")
    assert np.load(tmp_path / "out" / "train.npy").shape == (3, 4)
    assert np.load(tmp_path / "out" / "test.npy").shape == (2, 4)
