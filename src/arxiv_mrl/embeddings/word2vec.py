"""Word2Vec embedder: skip-gram vectors trained on the train split, mean-pooled per paper."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from arxiv_mrl.embeddings.base import Embedder, l2_normalize


class Word2VecEmbedder(Embedder):
    name = "w2v"
    family = "classical"

    def __init__(
        self,
        *,
        vector_size: int = 512,
        window: int = 5,
        epochs: int = 10,
        min_count: int = 2,
        sg: int = 1,
        seed: int = 0,
    ) -> None:
        self.vector_size = vector_size
        self.window = window
        self.epochs = epochs
        self.min_count = min_count
        self.sg = sg
        self.seed = seed
        self.model: Any = None

    def fit(self, texts: Sequence[str]) -> None:
        from gensim.models import Word2Vec

        self.model = Word2Vec(
            [t.lower().split() for t in texts],
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            sg=self.sg,
            epochs=self.epochs,
            seed=self.seed,
            workers=1,  # single worker + seed keeps training reproducible
        )
        self.dim = self.vector_size

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        vectors = self.model.wv
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            known = [vectors[w] for w in text.lower().split() if w in vectors]
            if known:
                out[i] = np.mean(known, axis=0)
        return l2_normalize(out)
