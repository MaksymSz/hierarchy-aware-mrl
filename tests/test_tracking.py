"""Flattening metrics for MLflow, run metadata and logging evaluation and data runs."""

import shutil
from pathlib import Path

import pytest

from arxiv_mrl.evaluation.tracking import flatten_metrics, log_to_mlflow
from arxiv_mrl.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = {
    "model": "tfidf_svd",
    "model_family": "classical",
    "latency_us_per_paper": 12.5,
    "widths": {"64": {"accuracy": 0.5}},
}


def test_flatten_metrics_nested_sanitized_numeric_only() -> None:
    widths = {
        "64": {
            "accuracy": 0.5,
            "classifier": "head",
            "flag": True,
            "retrieval": {"precision@1": 0.25},
            "clustering": {"group": {"nmi": 0.1}},
        }
    }
    assert flatten_metrics(widths) == {
        "test/d64/accuracy": 0.5,
        "test/d64/retrieval/precision_at_1": 0.25,
        "test/d64/clustering/group/nmi": 0.1,
    }


def test_log_to_mlflow_records_metrics_tags_and_artifact(tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    cfg = load_config(REPO_ROOT, "baseline")
    artifact = tmp_path / "metrics.json"
    artifact.write_text("{}", encoding="utf-8")
    previous = mlflow.get_tracking_uri()

    assert log_to_mlflow(RESULTS, artifact, tmp_path, cfg) is True
    assert mlflow.get_tracking_uri() == previous  # global tracking URI restored

    client = mlflow.MlflowClient(tracking_uri=(tmp_path / "outputs" / "mlruns").resolve().as_uri())
    experiment = client.get_experiment_by_name("arxiv-mrl")
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].data.metrics["test/d64/accuracy"] == 0.5
    assert runs[0].data.metrics["test/latency_us_per_paper"] == 12.5
    assert runs[0].data.tags["model"] == "tfidf_svd"
    assert [a.path for a in client.list_artifacts(runs[0].info.run_id)] == ["metrics.json"]


def test_log_to_mlflow_skips_when_not_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("arxiv_mrl.evaluation.tracking.importlib.util.find_spec", lambda name: None)
    cfg = load_config(REPO_ROOT, "baseline")
    assert log_to_mlflow(RESULTS, tmp_path / "metrics.json", tmp_path, cfg) is False


def test_param_batches_cap_length_and_count() -> None:
    from arxiv_mrl.utils.tracking import param_batches

    batches = list(param_batches({f"k{i}": "x" * 600 for i in range(150)} | {"none": None}))
    assert [len(b) for b in batches] == [100, 50]
    assert all(len(v) == 500 for b in batches for v in b.values())


def test_flatten_params_nested_and_sequences() -> None:
    from arxiv_mrl.utils.tracking import flatten_params

    assert flatten_params({"a": {"b": (1, 2), "c": 3}, "d": "x"}) == {
        "a.b": "(1, 2)",
        "a.c": 3,
        "d": "x",
    }


def test_provenance_tags_keep_dataset_identity_and_flag_foreign_commit(tmp_path: Path) -> None:
    from arxiv_mrl.utils.tracking import provenance_tags

    tags = provenance_tags(
        tmp_path, {"dataset_fingerprint": "abc", "git_sha": "old", "split_sizes": {"train": 1}}
    )
    assert tags["dataset_fingerprint"] == "abc"
    assert "split_sizes" not in tags
    assert tags["train_git_sha"] == "old"  # tmp_path is not a git repo: no current sha


def test_log_to_mlflow_adds_params_provenance_and_configs(tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    cfg = load_config(tmp_path, "baseline")
    artifact = tmp_path / "metrics.json"
    artifact.write_text("{}", encoding="utf-8")

    log_to_mlflow(RESULTS, artifact, tmp_path, cfg, provenance={"dataset_fingerprint": "abc"})

    client = mlflow.MlflowClient(tracking_uri=(tmp_path / "outputs" / "mlruns").resolve().as_uri())
    run = client.search_runs([client.get_experiment_by_name("arxiv-mrl").experiment_id])[0]
    assert run.data.params["training.batch_size"] == str(cfg.training.batch_size)
    assert run.data.tags["dataset_fingerprint"] == "abc"
    assert run.data.tags["experiment"] == "baseline"
    configs = {a.path for a in client.list_artifacts(run.info.run_id, "configs")}
    assert {"configs/training.yaml", "configs/baseline.yaml"} <= configs


def test_log_data_run_records_row_counts_and_sizes(tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    from arxiv_mrl.utils.tracking import log_data_run

    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    cfg = load_config(tmp_path, "baseline")
    interim, processed = tmp_path / cfg.data.interim_dir, tmp_path / cfg.data.processed_dir
    (interim / "dedup").mkdir(parents=True)
    (processed / "split").mkdir(parents=True)
    (interim / "dedup" / "meta.json").write_text('{"input_rows": 10, "output_rows": 8}')
    (processed / "split" / "meta.json").write_text('{"row_counts": {"train": 6, "test": 2}}')
    (processed / "vocabulary.txt").write_text("a\nb\nc\n")
    (processed / "label_maps.json").write_text('{"category": {"x": 0, "y": 1}}')

    assert log_data_run(tmp_path, cfg) is True

    client = mlflow.MlflowClient(tracking_uri=(tmp_path / "outputs" / "mlruns").resolve().as_uri())
    run = client.search_runs([client.get_experiment_by_name("arxiv-mrl").experiment_id])[0]
    assert run.data.tags["stage"] == "data"
    assert run.data.metrics["rows/dedup_in"] == 10
    assert run.data.metrics["rows/dedup_out"] == 8
    assert run.data.metrics["rows/split_train"] == 6
    assert run.data.metrics["vocab/size"] == 3
    assert run.data.metrics["labels/category"] == 2
