"""Evaluation plots: files are written, can be disabled, and one failure never blocks the rest."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from test_scoring import _context, _extraction, _labels
from test_training import _write_cache

from arxiv_mrl.evaluation import plots
from arxiv_mrl.evaluation.evaluator import evaluate
from arxiv_mrl.evaluation.plots import write_plots
from arxiv_mrl.evaluation.scoring import score_widths
from arxiv_mrl.utils.config import load_config

EXPECTED = {
    "metrics_vs_width.png",
    "confusion_group.png",
    "confusion_category.png",
    "per_class_f1.png",
    "embedding_umap.png",
}


@pytest.fixture(autouse=True)
def fake_umap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real UMAP JIT-compiles for tens of seconds; the layout itself is not under test."""
    monkeypatch.setattr(
        plots, "_umap_2d", lambda embeddings, seed: np.asarray(embeddings[:, :2], dtype=float)
    )


def _write(tmp_path: Path, levels: tuple[str, ...] = ("group", "archive", "category")) -> Any:
    train, test = [i % 5 for i in range(40)], [i % 5 for i in range(20)]
    extraction, ctx = _extraction(train, test), _context((10, 16), levels)
    train_labels, test_labels = _labels(train), _labels(test)
    predictions: dict[int, dict[str, torch.Tensor]] = {}
    widths = score_widths(extraction, train_labels, test_labels, ctx, predictions)
    results = {"model": "demo", "widths": widths}
    return write_plots(
        results, extraction, predictions, train_labels, test_labels, ctx, tmp_path / "plots"
    )


def test_write_plots_produces_every_file(tmp_path: Path) -> None:
    written = _write(tmp_path)
    assert {p.name for p in written} == EXPECTED
    assert all(p.stat().st_size > 0 for p in written)


def test_category_only_model_still_gets_group_confusion(tmp_path: Path) -> None:
    written = _write(tmp_path, levels=("category",))
    assert "confusion_group.png" in {p.name for p in written}  # derived from category predictions


def test_one_failing_plot_does_not_block_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(embeddings: Any, seed: int) -> Any:
        raise RuntimeError("umap exploded")

    monkeypatch.setattr(plots, "_umap_2d", boom)
    written = _write(tmp_path)
    assert {p.name for p in written} == EXPECTED - {"embedding_umap.png"}


def test_no_scored_widths_writes_nothing(tmp_path: Path) -> None:
    train, test = [i % 5 for i in range(40)], [i % 5 for i in range(20)]
    result = write_plots(
        {"model": "demo", "widths": {}},
        _extraction(train, test),
        {},
        _labels(train),
        _labels(test),
        _context((10,)),
        tmp_path / "plots",
    )
    assert result == [] and not (tmp_path / "plots").exists()


def test_evaluate_writes_plots_and_can_disable_them(tmp_path: Path) -> None:
    from test_evaluate_pipeline import _small_config, _write_manifest

    _write_cache(tmp_path)
    _write_manifest(tmp_path)
    config = _small_config(tmp_path)
    off = evaluate(config, tmp_path, embedder="bow_svd", plots=False)
    assert not (off.parent / "plots").exists()
    on = evaluate(config, tmp_path, embedder="bow_svd")
    assert (on.parent / "plots" / "metrics_vs_width.png").is_file()
    config_off = dataclasses.replace(
        config, evaluation=dataclasses.replace(config.evaluation, plots=False)
    )
    (on.parent / "plots" / "metrics_vs_width.png").unlink()
    evaluate(config_off, tmp_path, embedder="bow_svd")
    assert not (on.parent / "plots" / "metrics_vs_width.png").exists()
    assert load_config(tmp_path, "baseline").evaluation.plots is True
