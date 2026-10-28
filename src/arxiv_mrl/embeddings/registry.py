"""Name -> embedder factory for the benchmark's baseline models."""

from collections.abc import Mapping
from typing import Any

from arxiv_mrl.embeddings.base import Embedder
from arxiv_mrl.embeddings.huggingface import HuggingFaceEmbedder
from arxiv_mrl.embeddings.sparse import bow_svd, tfidf_svd
from arxiv_mrl.embeddings.word2vec import Word2VecEmbedder
from arxiv_mrl.utils.config import ProjectConfig

EMBEDDERS = ("bow_svd", "tfidf_svd", "w2v", "minilm")


def _normalize(params: Mapping[str, Any]) -> dict[str, Any]:
    """YAML has no tuples; scikit-learn wants one for ``ngram_range``."""
    out = dict(params)
    if isinstance(out.get("ngram_range"), list):
        out["ngram_range"] = tuple(out["ngram_range"])
    return out


def build_embedder(
    name: str, config: ProjectConfig, params: Mapping[str, Any] | None = None
) -> Embedder:
    """Instantiate a baseline embedder; ``params`` override its constructor defaults.

    Examples: ``w2v`` with ``{sg: 0}`` is CBOW, ``minilm`` with ``{model_name: ...}`` swaps the
    pretrained model, ``tfidf_svd`` with ``{ngram_range: [1, 3]}`` widens the n-grams.
    """
    seed = config.training.seed
    extra = _normalize(params or {})
    if name == "bow_svd":
        return bow_svd(seed, **extra)
    if name == "tfidf_svd":
        return tfidf_svd(seed, **extra)
    if name == "w2v":
        return Word2VecEmbedder(
            **{"vector_size": config.model.embedding_dim, "seed": seed, **extra}
        )
    if name == "minilm":
        return HuggingFaceEmbedder(**{"device": config.training.device, **extra})
    raise ValueError(f"Unknown embedder {name!r}; choose from {EMBEDDERS}")
