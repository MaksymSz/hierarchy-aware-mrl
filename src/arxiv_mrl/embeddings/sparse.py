"""BoW and TF-IDF (LSA) embedders: sparse vectorizer followed by a truncated SVD."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from arxiv_mrl.embeddings.base import Embedder, l2_normalize


class SparseSvdEmbedder(Embedder):
    family = "classical"

    def __init__(
        self, name: str, vectorizer: Any, *, n_components: int = 512, seed: int = 0
    ) -> None:
        self.name = name
        self.vectorizer = vectorizer
        self.n_components = n_components
        self.seed = seed
        self.svd: Any = None

    def fit(self, texts: Sequence[str]) -> None:
        matrix = self.vectorizer.fit_transform(texts)
        components = min(self.n_components, matrix.shape[1] - 1, matrix.shape[0] - 1)
        if components < 1:
            raise ValueError(f"Corpus too small for {self.name}: need > 1 document and feature")
        self.svd = TruncatedSVD(n_components=components, random_state=self.seed).fit(matrix)
        self.dim = components

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        return l2_normalize(self.svd.transform(self.vectorizer.transform(texts)))


def bow_svd(seed: int, **vectorizer_kwargs: Any) -> SparseSvdEmbedder:
    """Binary bag-of-words -> TruncatedSVD(512)."""
    params: dict[str, Any] = {"binary": True, "ngram_range": (1, 1), "min_df": 2}
    return SparseSvdEmbedder(
        "bow_svd", CountVectorizer(**{**params, **vectorizer_kwargs}), seed=seed
    )


def tfidf_svd(seed: int, **vectorizer_kwargs: Any) -> SparseSvdEmbedder:
    """Sublinear TF-IDF over uni+bigrams -> TruncatedSVD(512) (LSA)."""
    params: dict[str, Any] = {
        "ngram_range": (1, 2),
        "min_df": 3,
        "max_df": 0.5,
        "sublinear_tf": True,
    }
    return SparseSvdEmbedder(
        "tfidf_svd", TfidfVectorizer(**{**params, **vectorizer_kwargs}), seed=seed
    )
