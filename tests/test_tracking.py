"""Flattening metrics for MLflow and logging an evaluation run."""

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
