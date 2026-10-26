"""Pretrained sentence-transformers embedder (zero-shot, no fine-tuning)."""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from arxiv_mrl.embeddings.base import Embedder

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _default_loader(model_name: str, device: str) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device)


class HuggingFaceEmbedder(Embedder):
    """Nothing is learned; ``fit`` only loads the model and reads its native width."""

    name = "minilm"
    family = "pretrained"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        device: str = "cpu",
        batch_size: int = 64,
        loader: Callable[[str, str], Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._loader = loader
        self._model: Any = None

    def fit(self, texts: Sequence[str]) -> None:
        loader = self._loader or _default_loader  # looked up at call time (patchable in tests)
        self._model = loader(self.model_name, self.device)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)
