"""Baseline embedders: shapes, normalization, train-only fitting and the registry."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from arxiv_mrl.embeddings.base import l2_normalize
from arxiv_mrl.embeddings.huggingface import HuggingFaceEmbedder
from arxiv_mrl.embeddings.registry import EMBEDDERS, build_embedder
from arxiv_mrl.embeddings.sparse import bow_svd, tfidf_svd
from arxiv_mrl.embeddings.word2vec import Word2VecEmbedder
from arxiv_mrl.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
TEXTS = [f"alpha{i % 3} beta{i % 4} gamma{i % 5} shared token{i}" for i in range(30)]


def test_l2_normalize_rows_and_zero_rows() -> None:
    out = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    np.testing.assert_allclose(out[0], [0.6, 0.8], rtol=1e-6)
    assert not out[1].any()
    assert out.dtype == np.float32


@pytest.mark.parametrize("factory", [bow_svd, tfidf_svd])
def test_sparse_embedders_fit_on_train_only(factory: Any) -> None:
    emb = factory(0, min_df=1, max_df=1.0) if factory is tfidf_svd else factory(0, min_df=1)
    emb.fit(TEXTS[:20])
    assert 0 < emb.dim <= 19
    out = emb.encode(TEXTS[20:])
    assert out.shape == (10, emb.dim) and out.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)
    assert "token25" not in emb.vectorizer.vocabulary_  # held-out words never enter the vocabulary


def test_sparse_embedder_is_deterministic() -> None:
    a, b = tfidf_svd(3, min_df=1, max_df=1.0), tfidf_svd(3, min_df=1, max_df=1.0)
    a.fit(TEXTS)
    b.fit(TEXTS)
    np.testing.assert_allclose(a.encode(TEXTS), b.encode(TEXTS), atol=1e-6)


def test_sparse_embedder_rejects_tiny_corpus() -> None:
    with pytest.raises(ValueError, match="too small"):
        bow_svd(0, min_df=1).fit(["only one document"])


def test_word2vec_embedder_shapes_and_unknown_tokens() -> None:
    emb = Word2VecEmbedder(vector_size=16, epochs=2, min_count=1, seed=0)
    emb.fit(TEXTS)
    out = emb.encode(["alpha1 beta2", "completely unseen words"])
    assert out.shape == (2, 16) and emb.dim == 16 and out.dtype == np.float32
    assert np.linalg.norm(out[0]) == pytest.approx(1.0, abs=1e-5)
    assert not out[1].any()


class _StubModel:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return 6

    def encode(self, texts: list[str], **kwargs: Any) -> np.ndarray[Any, Any]:
        self.calls.append(kwargs)
        return np.tile(np.arange(1, 7, dtype=np.float64), (len(texts), 1))


def test_huggingface_embedder_uses_injected_loader() -> None:
    stub = _StubModel()
    emb = HuggingFaceEmbedder(loader=lambda name, device: stub)
    emb.fit([])
    assert emb.dim == 6 and emb.name == "minilm" and emb.family == "pretrained"
    out = emb.encode(["a", "b"])
    assert out.shape == (2, 6) and out.dtype == np.float32
    assert stub.calls[0]["normalize_embeddings"] is True


def test_registry_builds_every_embedder_without_loading_models() -> None:
    cfg = load_config(REPO_ROOT, "baseline")
    for name in EMBEDDERS:
        assert build_embedder(name, cfg).name == name
    with pytest.raises(ValueError, match="Unknown embedder"):
        build_embedder("nope", cfg)
