"""Flattening metrics for MLflow, run metadata and logging evaluation and data runs."""

import shutil
from pathlib import Path

import pytest

from arxiv_mrl.evaluation.tracking import flatten_metrics, log_to_mlflow, width_table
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


def test_width_table_one_row_per_width_sorted() -> None:
    widths = {
        "128": {"accuracy": 0.6, "retrieval": {"precision@1": 0.3}},
        "64": {"accuracy": 0.5},
    }
    assert width_table(widths) == {
        "dim": [64, 128],
        "accuracy": [0.5, 0.6],
        "retrieval/precision_at_1": [None, 0.3],
    }


def test_log_to_mlflow_records_metrics_tags_and_artifact(tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    cfg = load_config(REPO_ROOT, "baseline")
    artifact = tmp_path / "metrics.json"
    artifact.write_text("{}", encoding="utf-8")
    previous = mlflow.get_tracking_uri()

    checkpoint = tmp_path / "best.ckpt"
    checkpoint.write_bytes(b"ckpt")
    category_f1 = {"category": ["cs.LG"], "f1": [0.4]}

    assert (
        log_to_mlflow(
            RESULTS, artifact, tmp_path, cfg, category_f1=category_f1, checkpoint=checkpoint
        )
        is True
    )
    assert mlflow.get_tracking_uri() == previous  # global tracking URI restored

    client = mlflow.MlflowClient(tracking_uri=(tmp_path / "outputs" / "mlruns").resolve().as_uri())
    experiment = client.get_experiment_by_name("arxiv-mrl")
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].data.metrics["test/d64/accuracy"] == 0.5
    assert runs[0].data.metrics["test/latency_us_per_paper"] == 12.5
    assert runs[0].data.tags["model"] == "tfidf_svd"
    run_id = runs[0].info.run_id
    assert sorted(a.path for a in client.list_artifacts(run_id)) == ["eval", "metrics.json", "model"]
    assert sorted(a.path for a in client.list_artifacts(run_id, "eval")) == [
        "eval/per_category_f1.json",
        "eval/width_results.json",
    ]
    assert [a.path for a in client.list_artifacts(run_id, "model")] == ["model/best.ckpt"]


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


def test_benchmark_logger_logs_cell_artifact_and_summary_table(tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    from arxiv_mrl.benchmark.tracking import MlflowLogger

    uri = (tmp_path / "mlruns").resolve().as_uri()
    record = {
        "status": "ok",
        "cell_id": "emb|prefix|64|logreg|0",
        "embedder": "emb",
        "classifier": "logreg",
        "reduction": "prefix",
        "dim": 64,
        "seed": 0,
        "test_macro_f1": 0.5,
    }
    tracker = MlflowLogger("bench", uri)
    tracker.log(record)
    tracker.log_summary([record, {"status": "failed", "cell_id": "x"}])
    tracker.close()

    client = mlflow.MlflowClient(tracking_uri=uri)
    runs = client.search_runs([client.get_experiment_by_name("bench").experiment_id])
    by_name = {r.info.run_name: r.info.run_id for r in runs}
    assert [a.path for a in client.list_artifacts(by_name[record["cell_id"]])] == ["cell.json"]
    assert [a.path for a in client.list_artifacts(by_name["summary"], "eval")] == [
        "eval/cells.json"
    ]


def test_benchmark_logger_logs_report_artifacts_and_metrics(tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    from arxiv_mrl.benchmark.tracking import MlflowLogger

    run_dir = tmp_path / "bench_run"
    (run_dir / "figures").mkdir(parents=True)
    (run_dir / "comparison.md").write_text("# Comparison\n", encoding="utf-8")
    (run_dir / "custom_metrics.md").write_text("# Custom\n", encoding="utf-8")
    (run_dir / "summary.csv").write_text(
        "embedder,test_macro_f1,test_accuracy\na,0.5,0.6\nb,0.7,0.8\n",
        encoding="utf-8",
    )
    (run_dir / "significance.json").write_text(
        '{"status": "ok", "friedman_statistic": 5.2, "friedman_p_value": 0.02, '
        '"nemenyi_critical_difference": 1.5, "models": 3, "blocks": 10}',
        encoding="utf-8",
    )
    (run_dir / "figures" / "macro_f1_vs_dim.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    uri = (tmp_path / "mlruns").resolve().as_uri()
    tracker = MlflowLogger("bench-report", uri)
    tracker.log_report(run_dir, run_name="v1")
    tracker.close()

    client = mlflow.MlflowClient(tracking_uri=uri)
    runs = client.search_runs([client.get_experiment_by_name("bench-report").experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.info.run_name == "report-v1"
    assert run.data.tags["stage"] == "benchmark-report"
    assert run.data.tags["run_name"] == "v1"
    assert run.data.metrics["num_configs"] == 2.0
    assert run.data.metrics["best_test_macro_f1"] == 0.7
    assert run.data.metrics["best_test_accuracy"] == 0.8
    assert run.data.metrics["friedman_statistic"] == 5.2
    assert run.data.metrics["friedman_p_value"] == 0.02
    assert run.data.metrics["nemenyi_critical_difference"] == 1.5
    root_artifacts = {a.path for a in client.list_artifacts(run.info.run_id)}
    expected_root = {"comparison.md", "custom_metrics.md", "significance.json", "tables", "plots"}
    assert expected_root <= root_artifacts
    assert [a.path for a in client.list_artifacts(run.info.run_id, "tables")] == [
        "tables/summary.csv"
    ]
    assert [a.path for a in client.list_artifacts(run.info.run_id, "plots")] == [
        "plots/macro_f1_vs_dim.png"
    ]


def test_benchmark_logger_log_report_skips_when_empty(tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    from arxiv_mrl.benchmark.tracking import MlflowLogger

    uri = (tmp_path / "mlruns").resolve().as_uri()
    tracker = MlflowLogger("bench-empty", uri)
    tracker.log_report(tmp_path / "missing")
    tracker.close()

    client = mlflow.MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name("bench-empty")
    assert client.search_runs([exp.experiment_id]) == []
