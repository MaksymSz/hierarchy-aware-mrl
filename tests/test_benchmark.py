"""Benchmark grid: config, planning, classifiers, tuning, runner, aggregation, significance."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from arxiv_mrl.benchmark.aggregate import (
    add_retention,
    aggregate,
    best_by_validation,
    d95,
    load_results,
    summarize,
)
from arxiv_mrl.benchmark.classifiers import (
    CLASSIFIERS,
    ClassifierContext,
    HierarchicalLogReg,
    build_classifier,
)
from arxiv_mrl.benchmark.config import (
    ClassifierSpec,
    TuningConfig,
    load_benchmark_config,
    parse_benchmark_config,
)
from arxiv_mrl.benchmark.data import BenchmarkData, SplitTargets
from arxiv_mrl.benchmark.embedding_store import EmbeddingSet
from arxiv_mrl.benchmark.grid import Cell, parse_shard, plan_cells, select_shard
from arxiv_mrl.benchmark.metrics import (
    balanced_accuracy,
    group_accuracy,
    macro_f1,
    score_predictions,
    top_k_accuracy,
)
from arxiv_mrl.benchmark.reduction import Reducer
from arxiv_mrl.benchmark.runner import (
    ResultSink,
    balanced_sample_weights,
    run_benchmark,
)
from arxiv_mrl.benchmark.significance import compare_models, nemenyi_critical_difference
from arxiv_mrl.benchmark.tuning import candidate_params, tune_and_fit

REPO = Path(__file__).resolve().parents[1]
NUM_CLASSES = 6
CATEGORY_TO_GROUP = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)


def _split(rng: np.random.Generator, per_class: int, noise: float, centers: np.ndarray, dim: int):
    y = np.repeat(np.arange(NUM_CLASSES), per_class)
    x = centers[y] + noise * rng.normal(size=(y.size, dim))
    order = rng.permutation(y.size)
    return x[order].astype(np.float32), y[order].astype(np.int64)


def make_world(dim: int = 64, noise: float = 1.0, seed: int = 0):
    """Embeddings + targets for 6 categories in 2 groups; some train rows have no label."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(NUM_CLASSES, dim)) * 1.5
    parts = {s: _split(rng, n, noise, centers, dim) for s, n in (("train", 40), ("val", 12), ("test", 15))}
    targets = {}
    for name, (_, y) in parts.items():
        mask = np.ones(y.size, dtype=bool)
        if name == "train":
            mask[:5] = False  # e.g. categories dropped by the rare-class policy
        targets[name] = SplitTargets(y, mask, CATEGORY_TO_GROUP[y], mask.copy())
    data = BenchmarkData(
        targets["train"],
        targets["val"],
        targets["test"],
        CATEGORY_TO_GROUP,
        tuple(f"cat{i}" for i in range(NUM_CLASSES)),
        "synthetic",
    )
    embeddings = {s: x for s, (x, _) in parts.items()}
    return data, embeddings


def make_embedding_set(label: str, embeddings: dict[str, np.ndarray], nested: bool = True):
    return EmbeddingSet(
        label, embeddings["train"], embeddings["val"], embeddings["test"], nested, "classical", 1.0
    )


def small_config(**overrides: Any):
    raw: dict[str, Any] = {
        "run_name": "unit",
        "dimensions": [16, 32],
        "seeds": [0],
        "reductions": ["prefix", "pca"],
        "retrieval": False,
        "tracking": False,
        "n_jobs": 1,
        "tuning": {"method": "grid", "max_trials": 4},
        "embedders": [
            {"name": "bow_svd", "label": "emb_a"},
            {"name": "w2v", "label": "emb_b"},
            {"name": "minilm", "label": "emb_c"},
        ],
        "classifiers": [
            {"name": "logreg", "search": {"C": [0.1, 1.0]}},
            {"name": "nearest_centroid"},
        ],
    }
    raw.update(overrides)
    return parse_benchmark_config(raw)


def test_shipped_benchmark_config_is_valid() -> None:
    cfg = load_benchmark_config(REPO)
    assert cfg.dimensions == tuple(sorted(cfg.dimensions))
    assert {c.name for c in cfg.classifiers} <= set(CLASSIFIERS)
    assert len({e.label for e in cfg.embedders}) == len(cfg.embedders)


@pytest.mark.parametrize(
    "patch, message",
    [
        ({"dimensions": [64, 32]}, "ascending"),
        ({"seeds": [1, 1]}, "seeds"),
        ({"reductions": ["umap"]}, "reductions"),
        ({"class_weighting": "magic"}, "class_weighting"),
        ({"tuning": {"method": "bayes"}}, "tuning.method"),
        ({"bogus": 1}, "unknown keys"),
        ({"classifiers": [{"name": "svm"}]}, "Unknown classifier"),
        ({"embedders": [{"name": "glove"}]}, "Unknown embedder"),
        ({"results_dir": "../escape"}, "relative"),
        ({"classifiers": [{"name": "logreg", "params": {"C": 1}, "search": {"C": [1]}}]}, "both"),
    ],
)
def test_config_rejects_bad_values(patch: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        small_config(**patch)


def test_config_rejects_duplicate_labels() -> None:
    with pytest.raises(ValueError, match="unique"):
        small_config(embedders=[{"name": "bow_svd"}, {"name": "bow_svd"}])


def test_plan_nested_embedders_only_use_prefix() -> None:
    cfg = small_config()
    cells, skipped = plan_cells(cfg, {"emb_a": 64, "emb_b": 64, "emb_c": 384})
    reductions = {(c.embedder, c.reduction) for c in cells}
    assert ("emb_a", "pca") not in reductions
    assert {("emb_b", "prefix"), ("emb_b", "pca")} <= reductions
    assert not skipped
    assert len(cells) == 5 * 2 * 2


def test_plan_skips_widths_above_native_dimension() -> None:
    cfg = small_config(dimensions=[16, 64, 512])
    cells, skipped = plan_cells(cfg, {"emb_a": 64, "emb_b": 64, "emb_c": 384})
    assert max(c.dim for c in cells if c.embedder == "emb_c") == 64
    assert {s["dim"] for s in skipped} == {512}
    assert all("native width" in s["reason"] for s in skipped)


def test_plan_nested_flag_from_artifact_and_config_override() -> None:
    cfg = small_config()
    cells, _ = plan_cells(cfg, native_nested={"emb_b": True})  # artifact says nested
    assert ("emb_b", "pca") not in {(c.embedder, c.reduction) for c in cells}
    forced = small_config(embedders=[{"name": "bow_svd", "label": "emb_a", "nested": False}])
    cells, _ = plan_cells(forced)
    assert ("emb_a", "pca") in {(c.embedder, c.reduction) for c in cells}


def test_cell_ids_are_unique_and_readable() -> None:
    cells, _ = plan_cells(small_config())
    ids = [c.cell_id for c in cells]
    assert len(set(ids)) == len(ids)
    assert Cell("e", "prefix", 32, "logreg", 3).cell_id == "e__prefix__d32__logreg__s3"


def test_shards_partition_the_cells_by_group() -> None:
    cells, _ = plan_cells(small_config())
    shards = [select_shard(cells, i, 3) for i in range(3)]
    assert sorted(c.cell_id for s in shards for c in s) == sorted(c.cell_id for c in cells)
    seen: set[tuple[str, str]] = set()
    for shard in shards:
        groups = {c.group for c in shard}
        assert not groups & seen
        seen |= groups
    assert parse_shard("1/4") == (1, 4)
    for bad in ("4/4", "x", "-1/2", "1-2"):
        with pytest.raises(ValueError):
            parse_shard(bad)


def _ctx() -> ClassifierContext:
    return ClassifierContext(NUM_CLASSES, CATEGORY_TO_GROUP, n_jobs=1)


def _xgboost_available() -> bool:
    try:
        import xgboost  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.parametrize("name", sorted(CLASSIFIERS))
def test_classifier_contract(name: str) -> None:
    if name == "xgboost" and not _xgboost_available():
        pytest.skip("xgboost not installed")
    data, emb = make_world(dim=16, noise=0.5)
    keep = data.train.category_mask & (data.train.category != 4)
    x, y = emb["train"][keep], data.train.category[keep]
    params = {"n_estimators": 10} if name in ("random_forest", "xgboost") else {}
    if name == "mlp":
        params = {"max_iter": 50}
    estimator = build_classifier(name, params, seed=0, ctx=_ctx())
    weights = balanced_sample_weights(y)
    estimator.fit(x, y, weights)
    proba = estimator.predict_proba(emb["test"])
    assert proba.shape == (emb["test"].shape[0], NUM_CLASSES)
    assert np.all(proba >= 0)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)
    assert float(proba[:, 4].max()) == 0.0
    accuracy = float((proba.argmax(axis=1) == data.test.category).mean())
    assert accuracy > 0.6, f"{name} should separate easy clusters, got {accuracy:.2f}"


@pytest.mark.parametrize("name", ["logreg", "knn", "nearest_centroid", "hier_topdown_logreg"])
def test_classifier_is_deterministic(name: str) -> None:
    data, emb = make_world(dim=16, noise=0.5)
    keep = data.train.category_mask
    outputs = []
    for _ in range(2):
        est = build_classifier(name, {}, seed=3, ctx=_ctx())
        est.fit(emb["train"][keep], data.train.category[keep], None)
        outputs.append(est.predict_proba(emb["test"]))
    assert np.allclose(outputs[0], outputs[1])


def test_classifier_handles_a_single_training_class() -> None:
    x = np.random.default_rng(0).normal(size=(10, 8)).astype(np.float32)
    est = build_classifier("logreg", {}, seed=0, ctx=_ctx())
    est.fit(x, np.full(10, 2, dtype=np.int64), None)
    proba = est.predict_proba(x)
    assert (proba.argmax(axis=1) == 2).all() and np.allclose(proba[:, 2], 1.0)


def test_hierarchical_classifier_chains_group_and_category_probability() -> None:
    data, emb = make_world(dim=16, noise=0.5)
    keep = data.train.category_mask
    clf = HierarchicalLogReg(_ctx(), seed=0)
    clf.fit(emb["train"][keep], data.train.category[keep])
    proba = clf.predict_proba(emb["test"])
    group_mass = np.stack([proba[:, CATEGORY_TO_GROUP == g].sum(axis=1) for g in (0, 1)], axis=1)
    pred_groups = group_mass.argmax(axis=1)
    assert np.allclose(group_mass.sum(axis=1), 1.0, atol=1e-4)
    assert (pred_groups == CATEGORY_TO_GROUP[data.test.category]).mean() > 0.8


def test_unknown_classifier_and_param_fail_loudly() -> None:
    with pytest.raises(ValueError, match="Unknown classifier"):
        build_classifier("svm", {}, seed=0, ctx=_ctx())
    with pytest.raises(TypeError):
        build_classifier("logreg", {"nonexistent": 1}, seed=0, ctx=_ctx())


def test_macro_f1_matches_scikit_learn_on_supported_classes() -> None:
    from sklearn.metrics import balanced_accuracy_score, f1_score

    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 6, 300)
    y_pred = np.where(rng.random(300) < 0.6, y_true, rng.integers(0, 8, 300))  # incl. unseen ids
    supported = np.unique(y_true)
    expected = f1_score(y_true, y_pred, labels=supported, average="macro", zero_division=0)
    assert macro_f1(y_true, y_pred) == pytest.approx(expected)
    assert balanced_accuracy(y_true, y_pred) == pytest.approx(
        balanced_accuracy_score(y_true, y_pred)
    )


def test_top_k_group_and_masked_scoring() -> None:
    proba = np.array([[0.5, 0.3, 0.2, 0, 0, 0], [0.1, 0.2, 0.7, 0, 0, 0]])
    assert top_k_accuracy(proba, np.array([1, 0]), 1) == 0.0
    assert top_k_accuracy(proba, np.array([1, 0]), 2) == 0.5
    assert top_k_accuracy(proba, np.array([1, 0]), 3) == 1.0
    assert group_accuracy(np.array([0, 3]), np.array([1, 4]), CATEGORY_TO_GROUP) == 1.0
    scores = score_predictions(
        proba, np.array([0, 5]), np.array([True, False]), CATEGORY_TO_GROUP
    )
    assert scores["accuracy"] == 1.0 and scores["num_samples"] == 1.0  # masked row ignored
    with pytest.raises(ValueError, match="No labeled rows"):
        score_predictions(proba, np.array([0, 5]), np.array([False, False]), CATEGORY_TO_GROUP)


def test_balanced_sample_weights_equalize_class_mass() -> None:
    y = np.array([0] * 8 + [1] * 2)
    w = balanced_sample_weights(y)
    assert w[y == 0].sum() == pytest.approx(w[y == 1].sum())
    assert w.mean() == pytest.approx(1.0)



def test_prefix_reduction_slices_then_normalizes() -> None:
    _, emb = make_world(dim=32)
    reducer = Reducer(emb["train"], emb["val"], emb["test"], strategy="prefix", seed=0)
    train, _, _ = reducer.get(8)
    assert train.shape == (emb["train"].shape[0], 8)
    assert np.allclose(np.linalg.norm(train, axis=1), 1.0, atol=1e-5)
    expected = emb["train"][:, :8] / np.linalg.norm(emb["train"][:, :8], axis=1, keepdims=True)
    assert np.allclose(train, expected, atol=1e-5)
    with pytest.raises(ValueError, match="exceeds"):
        reducer.get(33)


def test_pca_reduction_is_fitted_on_train_only() -> None:
    _, emb = make_world(dim=32)
    reducer = Reducer(emb["train"], emb["val"], emb["test"], strategy="pca", seed=0)
    tampered = emb["test"] + 100.0  # a train-only fit must not move when test data changes
    other = Reducer(emb["train"], emb["val"], tampered, strategy="pca", seed=0)
    assert np.allclose(reducer.get(8)[0], other.get(8)[0], atol=1e-5)
    assert not np.allclose(reducer.get(8)[2], other.get(8)[2])
    assert reducer.max_dim == 32


# ----------------------------------------------------------------------------------------------
# tuning
# ----------------------------------------------------------------------------------------------
def test_candidates_respect_the_trial_budget() -> None:
    spec = ClassifierSpec("knn", "knn", search={"n_neighbors": [1, 3, 5, 7], "weights": ["uniform", "distance"]})
    assert candidate_params(spec, TuningConfig("none"), 0) == [{}]
    assert len(candidate_params(spec, TuningConfig("grid", max_trials=20), 0)) == 8
    capped = candidate_params(spec, TuningConfig("random", max_trials=3), 7)
    assert len(capped) == 3 and capped == candidate_params(spec, TuningConfig("random", max_trials=3), 7)
    assert candidate_params(ClassifierSpec("logreg", "logreg"), TuningConfig("grid"), 0) == [{}]


def test_tuning_picks_by_validation_and_never_touches_test() -> None:
    data, emb = make_world(dim=16, noise=0.8)
    keep = data.train.category_mask
    spec = ClassifierSpec("knn", "knn", search={"n_neighbors": [1, 5, 15]})
    result = tune_and_fit(
        spec,
        TuningConfig("grid", max_trials=3),
        _ctx(),
        seed=0,
        x_train=emb["train"][keep],
        y_train=data.train.category[keep],
        sample_weight=None,
        x_val=emb["val"],
        y_val=data.val.category,
    )
    assert len(result.trials) == 3 and not result.truncated
    assert result.val_score == max(t["val_score"] for t in result.trials)
    assert result.params in [t["params"] for t in result.trials]


def test_tuning_budget_stops_after_at_least_one_trial() -> None:
    data, emb = make_world(dim=16)
    keep = data.train.category_mask
    spec = ClassifierSpec("logreg", "logreg", search={"C": [0.1, 1.0, 10.0]})
    result = tune_and_fit(
        spec,
        TuningConfig("grid", max_trials=3, max_cell_minutes=1e-12),
        _ctx(),
        seed=0,
        x_train=emb["train"][keep],
        y_train=data.train.category[keep],
        sample_weight=None,
        x_val=emb["val"],
        y_val=data.val.category,
    )
    assert result.truncated and len(result.trials) == 1


def _embeddings_for_three_models() -> tuple[BenchmarkData, dict[str, EmbeddingSet]]:
    data, _ = make_world()
    sets: dict[str, EmbeddingSet] = {}
    for label, noise, nested in (("emb_a", 0.6, True), ("emb_b", 1.2, False), ("emb_c", 2.4, False)):
        _, emb = make_world(dim=64, noise=noise)  # same seed => same labels, different clarity
        sets[label] = make_embedding_set(label, emb, nested)
    return data, sets


def test_run_resume_and_failure_isolation(tmp_path: Path) -> None:
    cfg = small_config(
        classifiers=[
            {"name": "logreg", "search": {"C": [0.1, 1.0]}},
            {"name": "nearest_centroid"},
            {"name": "knn", "label": "broken_knn", "params": {"bogus_arg": 1}},
        ]
    )
    data, sets = _embeddings_for_three_models()
    summary = run_benchmark(cfg, tmp_path, data=data, embeddings=sets)
    cells, _ = plan_cells(cfg, {"emb_a": 64, "emb_b": 64, "emb_c": 64})
    broken = [c for c in cells if c.classifier == "broken_knn"]
    assert summary.failed == len(broken) > 0
    assert summary.completed == len(cells) - len(broken)

    run_dir = cfg.run_dir(tmp_path)
    ok, failed = load_results(run_dir)
    assert len(ok) == summary.completed and len(failed) == len(broken)
    assert (failed["error"].str.contains("bogus_arg")).all()
    sample = ok.iloc[0]
    for key in ("test_macro_f1", "test_accuracy", "val_score", "n_trials", "tune_seconds"):
        assert key in ok.columns and np.isfinite(sample[key])
    assert 0.0 <= sample["test_macro_f1"] <= 1.0
    assert (run_dir / "predictions" / f"{sample['cell_id']}.npz").is_file()
    assert (run_dir / "plan.json").is_file()

    # Resume: nothing new succeeds; only the broken cells are retried (and fail again).
    again = run_benchmark(cfg, tmp_path, data=data, embeddings=sets)
    assert again.completed == 0 and again.already_done == summary.completed
    assert again.failed == len(broken)


def test_run_sharding_covers_every_cell_once(tmp_path: Path) -> None:
    cfg = small_config()
    data, sets = _embeddings_for_three_models()
    total = 0
    for i in range(2):
        total += run_benchmark(cfg, tmp_path, data=data, embeddings=sets, shard=(i, 2)).completed
    cells, _ = plan_cells(cfg, {"emb_a": 64, "emb_b": 64, "emb_c": 64})
    assert total == len(cells)
    ok, _ = load_results(cfg.run_dir(tmp_path))
    assert ok["cell_id"].is_unique and len(ok) == len(cells)
    assert {p.name for p in (cfg.run_dir(tmp_path) / "results").glob("cells-*.jsonl")} == {
        "cells-0-of-2.jsonl",
        "cells-1-of-2.jsonl",
    }


def test_missing_embeddings_are_reported_not_faked(tmp_path: Path) -> None:
    cfg = small_config()
    data, sets = _embeddings_for_three_models()
    del sets["emb_c"]
    summary = run_benchmark(cfg, tmp_path, data=data, embeddings=sets)
    assert summary.missing_embeddings == ["emb_c"]
    ok, _ = load_results(cfg.run_dir(tmp_path))
    assert "emb_c" not in set(ok["embedder"])


def test_only_cells_filter_and_tuning_override(tmp_path: Path) -> None:
    cfg = small_config()
    data, sets = _embeddings_for_three_models()
    target = "emb_a__prefix__d16__logreg__s0"
    summary = run_benchmark(
        cfg, tmp_path, data=data, embeddings=sets, only_cells={target}, tuning_method="none"
    )
    assert summary.completed == 1
    ok, _ = load_results(cfg.run_dir(tmp_path))
    assert list(ok["cell_id"]) == [target] and int(ok.iloc[0]["n_trials"]) == 1


def test_better_embeddings_score_higher_and_selection_uses_validation(tmp_path: Path) -> None:
    cfg = small_config(seeds=[0, 1])
    data, sets = _embeddings_for_three_models()
    run_benchmark(cfg, tmp_path, data=data, embeddings=sets)
    ok, _ = load_results(cfg.run_dir(tmp_path))
    summary = summarize(ok)
    assert (summary["num_seeds"] == 2).all()
    by_model = summary[summary["classifier"] == "logreg"].groupby("embedder")["test_macro_f1"].mean()
    assert by_model["emb_a"] > by_model["emb_c"]  # 0.6 noise beats 2.4 noise
    chosen = best_by_validation(summary)
    assert set(chosen["classifier"]) <= {"logreg", "nearest_centroid"}
    retention = add_retention(summary)
    top = retention[retention["dim"] == retention["dim"].max()]
    assert np.allclose(top["retention"], 1.0)
    assert {"embedder", "reduction", "classifier", "d95"} <= set(d95(summary).columns)


def test_aggregate_writes_report_and_significance(tmp_path: Path) -> None:
    cfg = small_config(dimensions=[16, 32, 64], seeds=[0, 1])
    data, sets = _embeddings_for_three_models()
    run_benchmark(cfg, tmp_path, data=data, embeddings=sets)
    run_dir = cfg.run_dir(tmp_path)
    outputs = aggregate(run_dir, cfg.run_name)
    assert outputs["comparison"].is_file() and outputs["results_csv"].is_file()
    text = outputs["comparison"].read_text()
    for heading in ("Top configurations", "Matryoshka retention", "Classifier dependence"):
        assert heading in text
    assert "emb_a" in text and "emb_b / pca" in text

    ok, _ = load_results(run_dir)
    result = compare_models(ok)
    assert result["status"] == "ok" and result["models"] == 5
    ranks = result["mean_ranks"]
    assert list(ranks)[0].startswith("emb_a") and ranks[list(ranks)[0]] < ranks[list(ranks)[-1]]
    assert result["nemenyi_critical_difference"] > 0


def test_significance_needs_enough_complete_blocks() -> None:
    import pandas as pd

    ok = pd.DataFrame(
        {
            "embedder": ["a", "b"],
            "reduction": ["prefix"] * 2,
            "dim": [16, 16],
            "classifier": ["logreg"] * 2,
            "seed": [0, 0],
            "test_macro_f1": [0.5, 0.6],
        }
    )
    assert compare_models(ok)["status"] == "insufficient_data"
    assert nemenyi_critical_difference(4, 12) == pytest.approx(
        2.569 * (4 * 5 / (6 * 12)) ** 0.5, rel=0.01
    )


def test_aggregate_without_results_does_not_crash(tmp_path: Path) -> None:
    outputs = aggregate(tmp_path / "empty", "empty")
    assert "No successful cells" in outputs["comparison"].read_text()


def test_result_sink_ignores_failed_records_when_resuming(tmp_path: Path) -> None:
    sink = ResultSink(tmp_path)
    sink.append_cell({"cell_id": "a", "status": "ok"})
    sink.append_cell({"cell_id": "b", "status": "failed"})
    assert sink.completed_ids() == {"a"}
    sink.append_retrieval({"embedder": "e", "reduction": "prefix", "dim": 32})
    assert sink.retrieval_keys() == {("e", "prefix", 32)}


def test_retrieval_is_computed_once_per_embedder_width(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    cfg = small_config(retrieval=True, retrieval_k=[1, 5], dimensions=[16])
    data, sets = _embeddings_for_three_models()
    run_benchmark(cfg, tmp_path, data=data, embeddings=sets)
    lines = [
        json.loads(line)
        for p in (cfg.run_dir(tmp_path) / "results").glob("retrieval-*.jsonl")
        for line in p.read_text().splitlines()
    ]
    keys = {(r["embedder"], r["reduction"], r["dim"]) for r in lines}
    assert len(keys) == len(lines) == 5
    assert all("precision@1" in r and "mrr@5" in r for r in lines)


def test_cli_bench_plan_and_missing_action(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("torch")
    from arxiv_mrl.cli import main

    shutil.copytree(REPO / "configs", tmp_path / "configs")
    assert main(["bench", "plan", "--root", str(tmp_path), "--run-id", "20260101T000000"]) == 0
    assert "cells" in capsys.readouterr().out
    assert (tmp_path / "outputs" / "20260101T000000" / "benchmark" / "plan.json").is_file()
    with pytest.raises(SystemExit):
        main(["bench", "--root", str(tmp_path)])
