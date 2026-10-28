"""Width reduction: prefix slicing (nested embeddings) or PCA fitted on train (everything else)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating[Any]]
Splits = tuple[FloatArray, FloatArray, FloatArray]


def l2_normalize(x: FloatArray) -> FloatArray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.asarray(x / np.maximum(norm, 1e-12), dtype=np.float32)


class Reducer:
    """Serves unit-norm ``[N, d]`` train/val/test matrices for any width ``d``.

    ``prefix`` slices the leading ``d`` coordinates (what a Matryoshka model is trained for).
    ``pca`` projects onto the top-``d`` principal components of the *train* embeddings, the
    standard post-hoc compression for models that were not trained to be nested. Rows are
    re-normalized after reduction, as the evaluation module's probes do.
    """

    def __init__(
        self, train: FloatArray, val: FloatArray, test: FloatArray, *, strategy: str, seed: int
    ) -> None:
        if strategy not in ("prefix", "pca"):
            raise ValueError(f"Unknown reduction {strategy!r}")
        self.strategy = strategy
        self._cache: dict[int, Splits] = {}
        if strategy == "pca":
            from sklearn.decomposition import PCA

            components = min(train.shape[1], train.shape[0] - 1)
            pca = PCA(n_components=components, random_state=seed).fit(train)
            p_train, p_val, p_test = (
                np.asarray(pca.transform(part), dtype=np.float32) for part in (train, val, test)
            )
            self._splits: Splits = (p_train, p_val, p_test)
        else:
            self._splits = (train, val, test)

    @property
    def max_dim(self) -> int:
        return int(self._splits[0].shape[1])

    def get(self, dim: int) -> Splits:
        if dim > self.max_dim:
            raise ValueError(f"width {dim} exceeds the {self.max_dim} available dimensions")
        if dim not in self._cache:
            s_train, s_val, s_test = (l2_normalize(np.asarray(p[:, :dim])) for p in self._splits)
            self._cache = {dim: (s_train, s_val, s_test)}
        return self._cache[dim]
