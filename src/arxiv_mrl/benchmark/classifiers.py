"""Classifier registry: every classifier maps [N, d] embeddings to [N, num_classes] probabilities."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating[Any]]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class ClassifierContext:
    """Facts about the label space that some classifiers need."""

    num_classes: int
    category_to_group: IntArray
    n_jobs: int = -1


class FullProbaClassifier:
    """Label-encodes to 0..k-1, fits ``estimator`` and scatters probabilities to full width."""

    def __init__(self, estimator: Any, num_classes: int, *, supports_weights: bool) -> None:
        self.estimator = estimator
        self.num_classes = num_classes
        self.supports_weights = supports_weights
        self.classes_: IntArray = np.empty(0, dtype=np.int64)

    def fit(
        self, x: FloatArray, y: IntArray, sample_weight: FloatArray | None = None
    ) -> FullProbaClassifier:
        self.classes_, encoded = np.unique(y, return_inverse=True)
        if self.classes_.size > 1:
            kwargs: dict[str, Any] = {}
            if sample_weight is not None and self.supports_weights:
                kwargs["sample_weight"] = sample_weight
            self.estimator.fit(x, encoded, **kwargs)
        return self

    def predict_proba(self, x: FloatArray) -> FloatArray:
        out = np.zeros((x.shape[0], self.num_classes), dtype=np.float32)
        if self.classes_.size == 1:
            cls_idx = self.classes_[0]
            if 0 <= cls_idx < self.num_classes:
                out[:, cls_idx] = 1.0
            return out
        seen = np.asarray(self.estimator.classes_, dtype=np.int64)
        target_indices = self.classes_[seen]
        valid = (target_indices >= 0) & (target_indices < self.num_classes)
        if np.any(valid):
            probs = self.estimator.predict_proba(x)
            out[:, target_indices[valid]] = probs[:, valid]
        return out


class CentroidClassifier:
    """Cosine prototype classifier: softmax over similarity to each class mean."""

    def __init__(self, temperature: float = 0.05) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature
        self.classes_: IntArray = np.empty(0, dtype=np.int64)
        self._centroids: FloatArray = np.empty((0, 0), dtype=np.float32)

    @staticmethod
    def _unit(x: FloatArray) -> FloatArray:
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        return np.asarray(x / np.maximum(norm, 1e-12), dtype=np.float32)

    def fit(
        self, x: FloatArray, y: IntArray, sample_weight: FloatArray | None = None
    ) -> CentroidClassifier:
        del sample_weight
        self.classes_ = np.unique(y)
        means = np.stack([x[y == c].mean(axis=0) for c in self.classes_])
        self._centroids = self._unit(means)
        return self

    def predict_proba(self, x: FloatArray) -> FloatArray:
        logits = self._unit(x) @ self._centroids.T / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        return np.asarray(probs / probs.sum(axis=1, keepdims=True), dtype=np.float32)


class HierarchicalLogReg:
    """Top-down local classifiers with probability chaining.

    ``p(category) = p(group) * p(category | group)``: one logistic regression over groups and
    one per group over that group's categories. Unlike hard routing, a wrong group guess can
    still be recovered when the within-group evidence is strong. Hierarchy lives in the
    classifier, so this works on top of any embedder.
    """

    supports_weights = True

    def __init__(
        self,
        ctx: ClassifierContext,
        *,
        seed: int,
        C: float = 1.0,  # noqa: N803 - sklearn spelling
        max_iter: int = 300,
    ) -> None:
        self.ctx = ctx
        self.seed = seed
        self.C = C
        self.max_iter = max_iter
        self._group: FullProbaClassifier | None = None
        self._local: dict[int, FullProbaClassifier] = {}
        self.classes_: IntArray = np.empty(0, dtype=np.int64)

    def _logreg(self, num_classes: int) -> FullProbaClassifier:
        from sklearn.linear_model import LogisticRegression

        estimator = LogisticRegression(C=self.C, max_iter=self.max_iter, random_state=self.seed)
        return FullProbaClassifier(estimator, num_classes, supports_weights=True)

    def fit(
        self, x: FloatArray, y: IntArray, sample_weight: FloatArray | None = None
    ) -> HierarchicalLogReg:
        mapping = self.ctx.category_to_group
        groups = mapping[y]
        num_groups = int(mapping.max()) + 1
        self.classes_ = np.unique(y)
        self._group = self._logreg(num_groups).fit(x, groups, sample_weight)
        self._local = {}
        for g in np.unique(groups):
            rows = groups == g
            weights = None if sample_weight is None else sample_weight[rows]
            self._local[int(g)] = self._logreg(self.ctx.num_classes).fit(x[rows], y[rows], weights)
        return self

    def predict_proba(self, x: FloatArray) -> FloatArray:
        assert self._group is not None, "fit before predict_proba"
        p_group = self._group.predict_proba(x)
        out = np.zeros((x.shape[0], self.ctx.num_classes), dtype=np.float32)
        for g, local in self._local.items():
            out += p_group[:, [g]] * local.predict_proba(x)
        return out


Estimator = Any
Builder = Callable[[Mapping[str, Any], int, ClassifierContext], Estimator]


@dataclass(frozen=True)
class ClassifierDef:
    name: str
    build: Builder
    description: str


def _tuples(params: Mapping[str, Any], *keys: str) -> dict[str, Any]:
    """YAML has no tuples; sklearn wants them for e.g. ``hidden_layer_sizes``."""
    merged = dict(params)
    for key in keys:
        if isinstance(merged.get(key), list):
            merged[key] = tuple(merged[key])
    return merged


def _logreg(params: Mapping[str, Any], seed: int, ctx: ClassifierContext) -> Estimator:
    from sklearn.linear_model import LogisticRegression

    merged = {"C": 1.0, "max_iter": 300, **params}
    est = LogisticRegression(random_state=seed, **merged)
    return FullProbaClassifier(est, ctx.num_classes, supports_weights=True)


def _knn(params: Mapping[str, Any], seed: int, ctx: ClassifierContext) -> Estimator:
    from sklearn.neighbors import KNeighborsClassifier

    del seed
    merged = {"n_neighbors": 15, "weights": "distance", **params}
    est = KNeighborsClassifier(metric="cosine", algorithm="brute", n_jobs=ctx.n_jobs, **merged)
    return FullProbaClassifier(est, ctx.num_classes, supports_weights=False)


def _forest(params: Mapping[str, Any], seed: int, ctx: ClassifierContext) -> Estimator:
    from sklearn.ensemble import RandomForestClassifier

    merged = {"n_estimators": 200, "class_weight": "balanced_subsample", **params}
    est = RandomForestClassifier(random_state=seed, n_jobs=ctx.n_jobs, **merged)
    return FullProbaClassifier(est, ctx.num_classes, supports_weights=True)


def _xgboost(params: Mapping[str, Any], seed: int, ctx: ClassifierContext) -> Estimator:
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError("xgboost is not installed; `uv sync --group bench`") from exc

    merged = {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.1, **params}
    est = XGBClassifier(
        tree_method="hist",
        objective="multi:softprob",
        random_state=seed,
        n_jobs=ctx.n_jobs,
        verbosity=0,
        **merged,
    )
    return FullProbaClassifier(est, ctx.num_classes, supports_weights=True)


def _mlp(params: Mapping[str, Any], seed: int, ctx: ClassifierContext) -> Estimator:
    from sklearn.neural_network import MLPClassifier

    merged = _tuples(
        {
            "hidden_layer_sizes": (256,),
            "alpha": 1e-4,
            "max_iter": 200,
            "early_stopping": True,
            **params,
        },
        "hidden_layer_sizes",
    )
    est = MLPClassifier(random_state=seed, **merged)
    return FullProbaClassifier(est, ctx.num_classes, supports_weights=False)


def _centroid(params: Mapping[str, Any], seed: int, ctx: ClassifierContext) -> Estimator:
    del seed
    return FullProbaClassifier(CentroidClassifier(**params), ctx.num_classes, supports_weights=False)


def _hier(params: Mapping[str, Any], seed: int, ctx: ClassifierContext) -> Estimator:
    return HierarchicalLogReg(ctx, seed=seed, **params)


CLASSIFIERS: dict[str, ClassifierDef] = {
    d.name: d
    for d in (
        ClassifierDef("logreg", _logreg, "Multinomial logistic regression (linear probe)"),
        ClassifierDef("knn", _knn, "k-nearest neighbours, cosine distance"),
        ClassifierDef("random_forest", _forest, "Random forest, balanced subsample weights"),
        ClassifierDef("xgboost", _xgboost, "Gradient-boosted trees (hist)"),
        ClassifierDef("mlp", _mlp, "One-hidden-layer MLP with early stopping"),
        ClassifierDef("nearest_centroid", _centroid, "Cosine prototype classifier"),
        ClassifierDef(
            "hier_topdown_logreg", _hier, "Top-down group -> category logreg, prob. chaining"
        ),
    )
}


def build_classifier(
    name: str, params: Mapping[str, Any], *, seed: int, ctx: ClassifierContext
) -> Estimator:
    """Instantiate an unfitted classifier by registry name."""
    try:
        definition = CLASSIFIERS[name]
    except KeyError:
        raise ValueError(f"Unknown classifier {name!r}; choose from {sorted(CLASSIFIERS)}") from None
    return definition.build(params, seed, ctx)
