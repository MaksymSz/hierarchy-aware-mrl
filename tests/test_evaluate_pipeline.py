"""Baseline-embedder evaluation end to end on a synthetic cache."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from test_training import PATHS, _write_cache

from arxiv_mrl.evaluation.corpus import collect_labels, load_split_texts
from arxiv_mrl.evaluation.evaluator import evaluate
from arxiv_mrl.training.datamodule import CachedTensorDataset, resolve_dataset_paths
from arxiv_mrl.utils.config import load_config


def _write_manifest(root: Path) -> None:
    """Raw text per paper in cache order; paper i has category i % 5, as in `_write_cache`."""
    rows = []
    for split, size in (("train", 40), ("val", 10), ("test", 10)):
        for i in range(size):
            c = i % 5
            noise = " ".join(f"noise{(i * 7 + j) % 23}" for j in range(8))
            rows.append(
                {
                    "split": split,
                    "title": f"Paper on topic{c}",
                    "abstract": f"category{c} category{c} category{c} {noise}",
                }
            )
    pd.DataFrame(rows).to_pickle(root / "data" / "processed" / "manifest.pkl")


def test_load_split_texts_aligns_with_cache(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    _write_manifest(tmp_path)
    paths = resolve_dataset_paths(load_config(tmp_path, "baseline"), tmp_path)
    texts = load_split_texts(paths, "test", expected=10)
    assert len(texts) == 10
    assert texts[3].startswith("Paper on topic3\n\ncategory3")
    with pytest.raises(ValueError, match="out of sync"):
        load_split_texts(paths, "test", expected=9)


def test_load_split_texts_requires_manifest(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    paths = resolve_dataset_paths(load_config(tmp_path, "baseline"), tmp_path)
    with pytest.raises(FileNotFoundError, match="manifest.pkl"):
        load_split_texts(paths, "train", expected=40)


def test_collect_labels_reads_targets_and_masks(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    labels = collect_labels(CachedTensorDataset(tmp_path / "data/processed/tensors/test"))
    assert labels.targets["category"].tolist() == [i % 5 for i in range(10)]
    assert labels.masks["archive"].tolist() == [PATHS[i % 5][2] for i in range(10)]
    assert labels.masks["category"].dtype.is_floating_point is False


class _StubMiniLM:
    """Stands in for sentence-transformers: 8-d deterministic vectors, no download."""

    def get_sentence_embedding_dimension(self) -> int:
        return 8

    def encode(self, texts: list[str], **kwargs: Any) -> np.ndarray[Any, Any]:
        rng = np.random.default_rng(0)
        return rng.normal(size=(len(texts), 8))


def _small_config(root: Path):  # noqa: ANN202
    cfg = load_config(root, "baseline")
    return dataclasses.replace(
        cfg,
        model=dataclasses.replace(cfg.model, token_embedding_dim=16),
        training=dataclasses.replace(cfg.training, batch_size=8, num_workers=0, device="cpu"),
        evaluation=dataclasses.replace(cfg.evaluation, dimensions=(4, 8, 16)),
    )


@pytest.mark.parametrize(
    ("name", "family", "widths"),
    [
        ("bow_svd", "classical", {"4", "8", "16"}),
        ("tfidf_svd", "classical", {"4", "8", "16"}),
        ("w2v", "classical", {"4", "8", "16"}),
        ("minilm", "pretrained", {"4", "8"}),  # 8-d stub: wider prefixes are skipped
    ],
)
def test_evaluate_baseline_embedders(
    name: str, family: str, widths: set[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cache(tmp_path)
    _write_manifest(tmp_path)
    monkeypatch.setattr(
        "arxiv_mrl.embeddings.huggingface._default_loader",
        lambda model_name, device: _StubMiniLM(),
    )
    out = evaluate(_small_config(tmp_path), tmp_path, embedder=name)

    assert out == tmp_path / "outputs" / "results" / name / "metrics.json"
    metrics = json.loads(out.read_text(encoding="utf-8"))
    assert metrics["schema_version"] == 2 and metrics["model"] == name
    assert metrics["model_family"] == family and "experiment" not in metrics
    assert metrics["num_test_papers"] == 10 and metrics["latency_us_per_paper"] > 0
    assert set(metrics["widths"]) == widths
    for entry in metrics["widths"].values():
        assert entry["classifier"] == "probe"
        for key in ("accuracy", "macro_f1", "micro_f1", "top3_accuracy", "group_accuracy"):
            assert 0.0 <= entry[key] <= 1.0
        assert 0.0 <= entry["hierarchical_consistency"] <= 1.0
        assert entry["top3_accuracy"] >= entry["accuracy"]
        assert {"precision@1", "recall@10", "mrr@10"} <= set(entry["retrieval"])
    assert (tmp_path / "outputs" / "embeddings" / name / "train.npy").exists()
    assert (tmp_path / "outputs" / "embeddings" / name / "test.npy").exists()
    assert (tmp_path / "outputs" / "mlruns").exists()  # MLflow run was logged


def test_evaluate_rejects_checkpoint_and_embedder_together(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    with pytest.raises(ValueError, match="either"):
        evaluate(_small_config(tmp_path), tmp_path, tmp_path / "x.ckpt", embedder="w2v")


def test_evaluate_unknown_embedder(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    with pytest.raises(ValueError, match="Unknown embedder"):
        evaluate(_small_config(tmp_path), tmp_path, embedder="nope")


def test_evaluate_embedder_needs_manifest(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    with pytest.raises(FileNotFoundError, match="manifest.pkl"):
        evaluate(_small_config(tmp_path), tmp_path, embedder="bow_svd")
