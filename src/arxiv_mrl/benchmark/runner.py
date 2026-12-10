"""Execute benchmark cells: reduce -> (tune) -> fit -> predict -> score -> persist."""

from __future__ import annotations

import dataclasses
import json
import logging
import time
import traceback
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from arxiv_mrl.benchmark.classifiers import ClassifierContext
from arxiv_mrl.benchmark.config import BenchmarkConfig, ClassifierSpec
from arxiv_mrl.benchmark.data import BenchmarkData
from arxiv_mrl.benchmark.embedding_store import EmbeddingSet, load_embedding_set
from arxiv_mrl.benchmark.grid import (
    Cell,
    plan_cells,
    read_native_dims,
    read_native_nested,
    select_shard,
    write_plan,
)
from arxiv_mrl.benchmark.metrics import score_predictions, top_k_ids
from arxiv_mrl.benchmark.reduction import Reducer, Splits
from arxiv_mrl.benchmark.tracking import MlflowLogger
from arxiv_mrl.benchmark.tuning import tune_and_fit

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
FloatArray = NDArray[np.floating[Any]]
IntArray = NDArray[np.int64]


@dataclass
class RunSummary:
    attempted: int = 0
    completed: int = 0
    failed: int = 0
    already_done: int = 0
    missing_embeddings: list[str] = field(default_factory=list)


class ResultSink:
    """Append-only result files under ``<run_dir>`` for one shard."""

    def __init__(self, run_dir: Path, shard: tuple[int, int] = (0, 1)) -> None:
        self.run_dir = run_dir
        tag = "all" if shard[1] == 1 else f"{shard[0]}-of-{shard[1]}"
        self.cells_file = run_dir / "results" / f"cells-{tag}.jsonl"
        self.retrieval_file = run_dir / "results" / f"retrieval-{tag}.jsonl"
        self.predictions_dir = run_dir / "predictions"

    @staticmethod
    def _read(pattern_dir: Path, prefix: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for path in sorted(pattern_dir.glob(f"{prefix}-*.jsonl")) if pattern_dir.is_dir() else []:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        return rows

    def completed_cells(self) -> list[dict[str, Any]]:
        rows = self._read(self.run_dir / "results", "cells")
        return [r for r in rows if r.get("status") == "ok"]

    def completed_ids(self) -> set[str]:
        return {r["cell_id"] for r in self.completed_cells()}

    def retrieval_keys(self) -> set[tuple[str, str, int]]:
        rows = self._read(self.run_dir / "results", "retrieval")
        return {(r["embedder"], r["reduction"], int(r["dim"])) for r in rows}

    @staticmethod
    def _append(path: Path, record: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")

    def append_cell(self, record: dict[str, Any]) -> None:
        self._append(self.cells_file, record)

    def append_retrieval(self, record: dict[str, Any]) -> None:
        self._append(self.retrieval_file, record)

    def save_predictions(self, cell_id: str, y_pred: IntArray, top3: IntArray) -> None:
        self.predictions_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.predictions_dir / f"{cell_id}.npz",
            y_pred=y_pred.astype(np.int16),
            top3=top3.astype(np.int16),
        )


def balanced_sample_weights(y: IntArray) -> FloatArray:
    """``n / (k * n_c)``: every present class gets the same total weight, mean weight is 1."""
    classes, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    weights = y.size / (classes.size * counts)
    return np.asarray(weights[inverse], dtype=np.float32)


def _training_rows(
    cell: Cell, spec: ClassifierSpec, data: BenchmarkData, x_train: FloatArray
) -> tuple[FloatArray, IntArray]:
    rows = data.train.category_mask
    x, y = x_train[rows], data.train.category[rows]
    cap = spec.max_train_samples
    if cap is not None and y.size > cap:
        rng = np.random.default_rng(cell.seed)
        keep = np.sort(rng.choice(y.size, size=cap, replace=False))
        x, y = x[keep], y[keep]
    return x, y


def run_cell(
    cell: Cell,
    spec: ClassifierSpec,
    cfg: BenchmarkConfig,
    data: BenchmarkData,
    splits: Splits,
    *,
    embedding: EmbeddingSet,
) -> tuple[dict[str, Any], IntArray, IntArray]:
    """Fit one classifier on one reduced embedding; returns (record, test predictions, top-3)."""
    x_train, x_val, x_test = splits
    x_fit, y_fit = _training_rows(cell, spec, data, x_train)
    weights = balanced_sample_weights(y_fit) if cfg.class_weighting == "balanced" else None
    val_rows = data.val.category_mask
    ctx = ClassifierContext(data.num_categories, data.category_to_group, cfg.n_jobs)

    result = tune_and_fit(
        spec,
        cfg.tuning,
        ctx,
        seed=cell.seed,
        x_train=x_fit,
        y_train=y_fit,
        sample_weight=weights,
        x_val=x_val[val_rows],
        y_val=data.val.category[val_rows],
    )
    start = time.perf_counter()
    proba = result.estimator.predict_proba(x_test)
    predict_seconds = time.perf_counter() - start
    metrics = score_predictions(proba, data.test.category, data.test.category_mask,
                                data.category_to_group)
    y_pred = proba.argmax(axis=1).astype(np.int64)
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "cell_id": cell.cell_id,
        "embedder": cell.embedder,
        "reduction": cell.reduction,
        "dim": cell.dim,
        "classifier": cell.classifier,
        "seed": cell.seed,
        "nested": embedding.nested,
        "family": embedding.family,
        "val_score": result.val_score,
        "tuning_metric": cfg.tuning.metric,
        "best_params": {**spec.params, **result.params},
        "n_trials": len(result.trials),
        "tuning_truncated": result.truncated,
        "n_train_used": int(y_fit.size),
        "tune_seconds": result.seconds,
        "predict_seconds": predict_seconds,
        "embed_latency_us_per_paper": embedding.latency_us_per_paper,
        "bytes_per_paper": cell.dim * 4,
        **{f"test_{k}": v for k, v in metrics.items()},
    }
    return record, y_pred, top_k_ids(proba, 3)


def _retrieval(splits: Splits, data: BenchmarkData, ks: tuple[int, ...]) -> dict[str, float]:
    """Cosine retrieval of labeled test papers against the labeled train corpus."""
    import torch

    from arxiv_mrl.evaluation.retrieval import retrieval_metrics

    x_train, _, x_test = splits
    query, corpus = data.test.category_mask, data.train.category_mask
    return retrieval_metrics(
        torch.from_numpy(x_test[query]),
        torch.from_numpy(x_train[corpus]),
        torch.from_numpy(data.test.category[query]),
        torch.from_numpy(data.train.category[corpus]),
        ks=ks,
    )


def _failure(cell: Cell, error: BaseException) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "failed",
        "cell_id": cell.cell_id,
        "embedder": cell.embedder,
        "reduction": cell.reduction,
        "dim": cell.dim,
        "classifier": cell.classifier,
        "seed": cell.seed,
        "error": f"{type(error).__name__}: {error}",
        "traceback": traceback.format_exc(limit=6),
    }


def run_benchmark(
    cfg: BenchmarkConfig,
    root: Path,
    *,
    data: BenchmarkData,
    shard: tuple[int, int] = (0, 1),
    only_cells: set[str] | None = None,
    fail_fast: bool = False,
    tuning_method: str | None = None,
    mlflow_uri: str | None = None,
    embeddings: Mapping[str, EmbeddingSet] | None = None,
) -> RunSummary:
    """Run (the shard of) every planned cell that has no ``ok`` record yet.

    ``embeddings`` lets callers inject in-memory embedding sets (tests); otherwise they are read
    from ``<run_dir>/embeddings``. Embedders whose embeddings are missing are reported in the
    summary and skipped, never faked.
    """
    if tuning_method is not None:
        cfg = dataclasses.replace(cfg, tuning=dataclasses.replace(cfg.tuning, method=tuning_method))
    run_dir = cfg.run_dir(root)
    sink = ResultSink(run_dir, shard)
    summary = RunSummary()

    cells, skipped = plan_cells(cfg, read_native_dims(run_dir, cfg), read_native_nested(run_dir, cfg))
    if shard[1] > 1:
        cells = select_shard(cells, *shard)
    if only_cells:
        cells = [c for c in cells if c.cell_id in only_cells]
    write_plan(run_dir / "plan.json", cells, skipped, cfg)
    done = sink.completed_ids()
    todo = [c for c in cells if c.cell_id not in done]
    summary.already_done = len(cells) - len(todo)
    logger.info("%d cells planned, %d already done, %d to run", len(cells), summary.already_done,
                len(todo))

    groups: dict[tuple[str, str], list[Cell]] = defaultdict(list)
    for cell in sorted(todo, key=lambda c: (c.group, c.dim, c.classifier, c.seed)):
        groups[cell.group].append(cell)

    tracker = MlflowLogger(cfg.mlflow_experiment, mlflow_uri, enabled=cfg.tracking)
    retrieved = sink.retrieval_keys()
    try:
        for (label, reduction), group_cells in groups.items():
            embedding = (embeddings or {}).get(label) or load_embedding_set(run_dir, label)
            if embedding is None:
                logger.warning("[%s] no embeddings; run `arxiv-mrl bench embed` first", label)
                if label not in summary.missing_embeddings:
                    summary.missing_embeddings.append(label)
                continue
            seed = group_cells[0].seed
            reducer = Reducer(
                np.asarray(embedding.train),
                np.asarray(embedding.val),
                np.asarray(embedding.test),
                strategy=reduction,
                seed=seed,
            )
            for cell in group_cells:
                summary.attempted += 1
                try:
                    splits = reducer.get(cell.dim)
                    if cfg.retrieval and (label, reduction, cell.dim) not in retrieved:
                        retrieved.add((label, reduction, cell.dim))
                        try:
                            sink.append_retrieval(
                                {
                                    "embedder": label,
                                    "reduction": reduction,
                                    "dim": cell.dim,
                                    **_retrieval(splits, data, cfg.retrieval_k),
                                }
                            )
                        except Exception:
                            logger.exception("[%s] retrieval at d=%d failed", label, cell.dim)
                    record, y_pred, top3 = run_cell(
                        cell, cfg.classifier(cell.classifier), cfg, data, splits,
                        embedding=embedding,
                    )
                    sink.save_predictions(cell.cell_id, y_pred, top3)
                    sink.append_cell(record)
                    tracker.log(record)
                    summary.completed += 1
                    logger.info(
                        "%s macro_f1=%.4f acc=%.4f (val %.4f, %d trials, %.1fs)",
                        cell.cell_id,
                        record["test_macro_f1"],
                        record["test_accuracy"],
                        record["val_score"],
                        record["n_trials"],
                        record["tune_seconds"],
                    )
                except Exception as exc:
                    if fail_fast:
                        raise
                    logger.exception("%s failed", cell.cell_id)
                    sink.append_cell(_failure(cell, exc))
                    summary.failed += 1
    finally:
        tracker.log_summary(sink.completed_cells())
        tracker.close()
    return summary
