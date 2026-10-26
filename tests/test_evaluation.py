"""Retrieval metrics, path assembly and checkpoint evaluation on a synthetic cache."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import torch
from test_training import LABEL_MAPS, _write_cache

from arxiv_mrl.data.taxonomy import Taxonomy
from arxiv_mrl.evaluation.clustering import clustering_metrics, purity
from arxiv_mrl.evaluation.evaluator import evaluate, find_latest_checkpoint
from arxiv_mrl.evaluation.metrics import hierarchical_consistency, predicted_paths
from arxiv_mrl.evaluation.retrieval import retrieval_metrics
from arxiv_mrl.training.trainer import Trainer
from arxiv_mrl.utils.config import load_config


def _toy() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    corpus = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    corpus_labels = torch.tensor([0, 1, 1, 0])
    queries = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    query_labels = torch.tensor([0, 1])
    return queries, corpus, query_labels, corpus_labels


def test_retrieval_known_values() -> None:
    queries, corpus, query_labels, corpus_labels = _toy()
    result = retrieval_metrics(queries, corpus, query_labels, corpus_labels, ks=(1, 2))
    # q0 ranks [0 (rel), 1, 3 (rel), 2]; q1 ranks [2 (rel), 3, 1 (rel), 0]
    assert result["precision@1"] == pytest.approx(1.0)
    assert result["precision@2"] == pytest.approx(0.5)
    assert result["recall@1"] == pytest.approx(0.5)
    assert result["recall@2"] == pytest.approx(0.5)
    assert result["mrr@2"] == pytest.approx(1.0)
    assert result["num_queries"] == 2 and result["num_queries_skipped"] == 0


def test_retrieval_chunking_is_invariant() -> None:
    torch.manual_seed(0)
    queries, corpus = torch.randn(30, 8), torch.randn(50, 8)
    q_labels, c_labels = torch.randint(0, 4, (30,)), torch.randint(0, 4, (50,))
    whole = retrieval_metrics(queries, corpus, q_labels, c_labels, ks=(1, 5, 10))
    chunked = retrieval_metrics(queries, corpus, q_labels, c_labels, ks=(1, 5, 10), chunk_size=7)
    assert whole == pytest.approx(chunked)


def test_retrieval_skips_queries_without_relevant_items() -> None:
    queries, corpus, _, corpus_labels = _toy()
    result = retrieval_metrics(queries, corpus, torch.tensor([0, 7]), corpus_labels, ks=(1,))
    assert result["num_queries"] == 1 and result["num_queries_skipped"] == 1
    with pytest.raises(ValueError, match="relevant"):
        retrieval_metrics(queries, corpus, torch.tensor([7, 8]), corpus_labels, ks=(1,))


def test_retrieval_mrr_zero_outside_cutoff() -> None:
    corpus = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    result = retrieval_metrics(
        torch.tensor([[1.0, 0.0]]), corpus, torch.tensor([1]), torch.tensor([0, 0, 1]), ks=(1, 2)
    )
    assert result["mrr@2"] == 0.0 and result["recall@2"] == 0.0


def test_retrieval_validates_inputs() -> None:
    queries, corpus, query_labels, corpus_labels = _toy()
    with pytest.raises(ValueError):
        retrieval_metrics(queries, corpus, query_labels, corpus_labels, ks=())
    with pytest.raises(ValueError):
        retrieval_metrics(queries[:, :1], corpus, query_labels, corpus_labels, ks=(1,))
    with pytest.raises(ValueError):
        retrieval_metrics(queries, corpus, query_labels[:1], corpus_labels, ks=(1,))


def test_predicted_paths_drops_archive_for_categories_without_one(taxonomy: Taxonomy) -> None:
    id_to_label = {lvl: {i: n for n, i in m.items()} for lvl, m in LABEL_MAPS.items()}
    paths = predicted_paths([0, 1, 0], [0, 0, 0], [0, 2, 2], id_to_label, taxonomy)
    assert paths == [
        ("g:cs", "cs.LG"),
        ("g:physics", "a:astro-ph", "astro-ph.CO"),
        ("g:cs", "a:astro-ph", "astro-ph.CO"),
    ]
    assert hierarchical_consistency(paths, taxonomy) == pytest.approx(2 / 3)


def _blobs(n_per: int = 20) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    centers = torch.tensor([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
    x = torch.cat([c + 0.05 * torch.randn(n_per, 3) for c in centers])
    return x, torch.arange(3).repeat_interleave(n_per)


def test_clustering_perfect_on_separated_blobs() -> None:
    x, y = _blobs()
    result = clustering_metrics(x, y, seed=0)
    for key in ("nmi", "ari", "homogeneity", "completeness", "v_measure", "purity"):
        assert result[key] == pytest.approx(1.0)
    assert result["silhouette_true_labels"] > 0.9
    assert result["num_clusters"] == 3 and result["num_samples"] == 60


def test_clustering_is_near_chance_for_random_labels_and_deterministic() -> None:
    torch.manual_seed(1)
    x, y = torch.randn(300, 8), torch.randint(0, 5, (300,))
    result = clustering_metrics(x, y, seed=3)
    assert abs(result["ari"]) < 0.05 and result["nmi"] < 0.15
    assert result == clustering_metrics(x, y, seed=3)


def test_clustering_ignores_embedding_scale() -> None:
    x, y = _blobs()
    scaled = x * torch.linspace(0.1, 10, x.size(0)).unsqueeze(1)
    assert clustering_metrics(scaled, y, seed=0)["nmi"] == pytest.approx(1.0)


def test_purity_known_value() -> None:
    import numpy as np

    labels = np.array([0, 0, 1, 1, 1, 2])
    clusters = np.array([0, 0, 0, 1, 1, 1])
    assert purity(labels, clusters) == pytest.approx(4 / 6)


def test_clustering_validates_inputs() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        clustering_metrics(torch.randn(5, 3), torch.zeros(5, dtype=torch.long), seed=0)
    with pytest.raises(ValueError):
        clustering_metrics(torch.randn(5, 3), torch.zeros(4, dtype=torch.long), seed=0)


@pytest.fixture(scope="module")
def taxonomy() -> Taxonomy:
    from test_training import NODES

    return Taxonomy(NODES)


def _train(tmp_path: Path, experiment: str):  # noqa: ANN202
    cfg = load_config(tmp_path, experiment)
    cfg = dataclasses.replace(
        cfg,
        model=dataclasses.replace(cfg.model, token_embedding_dim=16),
        training=dataclasses.replace(
            cfg.training, epochs=1, batch_size=8, num_workers=0, device="cpu"
        ),
    )
    return cfg, Trainer(cfg).fit(tmp_path)


def test_evaluate_writes_metrics_for_every_width(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    cfg, best = _train(tmp_path, "hierarchy_mrl")

    out = evaluate(cfg, tmp_path)  # newest run, resolved through fit_summary.json
    assert out == best.parents[1] / "results" / "metrics.json"
    assert find_latest_checkpoint(tmp_path, cfg) == best
    metrics = json.loads(out.read_text(encoding="utf-8"))

    assert metrics["experiment"] == "hierarchy_mrl" and metrics["split"] == "test"
    assert metrics["num_test_papers"] == 10
    assert metrics["retrieval_corpus"] == {"split": "train", "num_papers": 40}
    assert set(metrics["widths"]) == {"32", "64", "128", "256", "384", "512"}
    assert metrics["schema_version"] == 2 and metrics["model"] == "hierarchy_mrl"
    assert metrics["model_family"] == "neural"
    standard = tmp_path / "outputs" / "results" / "hierarchy_mrl" / "metrics.json"
    assert json.loads(standard.read_text(encoding="utf-8")) == metrics
    assert metrics["latency_us_per_paper"] > 0
    for dim, entry in metrics["widths"].items():
        for key in ("accuracy", "macro_f1", "micro_f1", "top3_accuracy", "group_accuracy"):
            assert 0.0 <= entry[key] <= 1.0
        assert 0.0 <= entry["hierarchical_consistency"] <= 1.0
        assert entry["top3_accuracy"] >= entry["accuracy"]
        assert entry["embedding_bytes_per_paper"] == int(dim) * 4
        assert entry["classifier"] == ("probe" if dim == "384" else "head")
        assert set(entry["retrieval"]) >= {"precision@1", "recall@10", "mrr@10"}
        assert {"group", "category"} <= set(entry["clustering"])
        for scores in entry["clustering"].values():
            assert -1.0 <= scores["ari"] <= 1.0 and 0.0 <= scores["nmi"] <= 1.0
            assert 0.0 < scores["purity"] <= 1.0
    assert metrics["clustering"]["algorithm"] == "kmeans"


def test_evaluate_flat_experiment_and_explicit_checkpoint(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    cfg, best = _train(tmp_path, "baseline")
    metrics = json.loads(evaluate(cfg, tmp_path, best).read_text(encoding="utf-8"))
    assert set(metrics["widths"]) == {"512"}
    assert metrics["widths"]["512"]["classifier"] == "head"
    assert "hierarchical_consistency" not in metrics["widths"]["512"]
    assert "group" in metrics["widths"]["512"]["clustering"]  # coarse structure, even if flat


def test_evaluate_rejects_checkpoint_of_another_experiment(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    _, best = _train(tmp_path, "baseline")
    other = load_config(tmp_path, "mrl")
    other = dataclasses.replace(
        other, model=dataclasses.replace(other.model, token_embedding_dim=16)
    )
    with pytest.raises(ValueError, match="differs"):
        evaluate(other, tmp_path, best)


def test_evaluate_without_runs_or_checkpoint(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    cfg = load_config(tmp_path, "baseline")
    with pytest.raises(FileNotFoundError, match="No trained run"):
        evaluate(cfg, tmp_path)
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        evaluate(cfg, tmp_path, tmp_path / "missing.ckpt")
