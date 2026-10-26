"""Common contract: fit on the train split only, then encode any texts to fixed-width vectors."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray


def l2_normalize(x: NDArray[np.floating[Any]]) -> NDArray[np.float32]:
    """Row-wise unit norm; all-zero rows stay zero."""
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    normalized: NDArray[np.float32] = (x / np.maximum(norm, 1e-12)).astype(np.float32)
    return normalized


class Embedder(ABC):
    """``dim`` is the native width, known after ``fit``; evaluation skips wider prefixes."""

    name: str
    family: str  # "classical" | "pretrained"
    device: str = "cpu"
    dim: int = 0

    @abstractmethod
    def fit(self, texts: Sequence[str]) -> None:
        """Learn any state (vocabulary, IDF, SVD, word vectors) from train texts only."""

    @abstractmethod
    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """[N, dim] float32, L2-normalized rows."""
