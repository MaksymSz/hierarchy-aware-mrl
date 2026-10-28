"""Hyper-parameter search on the validation split with a fixed per-cell trial budget."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from arxiv_mrl.benchmark.classifiers import ClassifierContext, Estimator, build_classifier
from arxiv_mrl.benchmark.config import ClassifierSpec, TuningConfig
from arxiv_mrl.benchmark.metrics import accuracy, macro_f1

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.floating[Any]]
IntArray = NDArray[np.int64]


@dataclass
class TuningResult:
    estimator: Estimator
    params: dict[str, Any]
    val_score: float
    trials: list[dict[str, Any]] = field(default_factory=list)
    truncated: bool = False
    seconds: float = 0.0


def candidate_params(spec: ClassifierSpec, tuning: TuningConfig, seed: int) -> list[dict[str, Any]]:
    """Search-space candidates: full grid when small, a seeded sample when above the budget.

    ``method: none`` (or an empty search space) yields the single fixed configuration, so every
    classifier gets the same *maximum* number of trials.
    """
    if tuning.method == "none" or not spec.search:
        return [{}]
    from sklearn.model_selection import ParameterGrid, ParameterSampler

    grid = list(ParameterGrid(spec.search))
    if len(grid) <= tuning.max_trials:
        return [dict(g) for g in grid]
    sampled = ParameterSampler(spec.search, n_iter=tuning.max_trials, random_state=seed)
    return [dict(s) for s in sampled]


def _score(metric: str, y_true: IntArray, y_pred: IntArray) -> float:
    return macro_f1(y_true, y_pred) if metric == "macro_f1" else accuracy(y_true, y_pred)


def tune_and_fit(
    spec: ClassifierSpec,
    tuning: TuningConfig,
    ctx: ClassifierContext,
    *,
    seed: int,
    x_train: FloatArray,
    y_train: IntArray,
    sample_weight: FloatArray | None,
    x_val: FloatArray,
    y_val: IntArray,
) -> TuningResult:
    """Fit every candidate on train, keep the best by validation score (no refit, no test peeking).

    The wall-clock budget (``tuning.max_cell_minutes``) is checked between trials, so at least
    one candidate always finishes; ``truncated`` records an early stop.
    """
    candidates = candidate_params(spec, tuning, seed)
    started = time.perf_counter()
    best: TuningResult | None = None
    trials: list[dict[str, Any]] = []
    truncated = False
    for index, extra in enumerate(candidates):
        if index and tuning.max_cell_minutes is not None:
            if (time.perf_counter() - started) / 60 > tuning.max_cell_minutes:
                truncated = True
                logger.warning(
                    "%s: tuning budget of %.1f min reached after %d/%d trials",
                    spec.label,
                    tuning.max_cell_minutes,
                    index,
                    len(candidates),
                )
                break
        params = {**spec.params, **extra}
        t0 = time.perf_counter()
        estimator = build_classifier(spec.name, params, seed=seed, ctx=ctx)
        estimator.fit(x_train, y_train, sample_weight)
        score = float("nan")
        if y_val.size:
            pred = estimator.predict_proba(x_val).argmax(axis=1).astype(np.int64)
            score = _score(tuning.metric, y_val, pred)
        trials.append(
            {"params": extra, "val_score": score, "seconds": time.perf_counter() - t0}
        )
        better = best is None or (np.isfinite(score) and not score <= best.val_score)
        if better:
            best = TuningResult(estimator, extra, score)
    assert best is not None
    best.trials = trials
    best.truncated = truncated
    best.seconds = time.perf_counter() - started
    return best
