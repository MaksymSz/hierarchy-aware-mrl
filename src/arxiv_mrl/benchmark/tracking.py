"""Optional MLflow logging of benchmark cells (one run per cell); never fails a cell."""

from __future__ import annotations

import csv
import importlib.util
import json
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_METRIC_KEYS = (
    "val_score",
    "test_accuracy",
    "test_macro_f1",
    "test_micro_f1",
    "test_balanced_accuracy",
    "test_top3_accuracy",
    "test_group_accuracy",
    "tune_seconds",
    "predict_seconds",
    "bytes_per_paper",
)


_REPORT_FILES = ("comparison.md", "custom_metrics.md", "significance.md", "significance.json")
_TABLE_FILES = (
    "results.csv",
    "summary.csv",
    "custom_cells.csv",
    "custom_summary.csv",
    "custom_curves.csv",
    "custom_cdi.csv",
    "custom_alignment.csv",
)


def _summary_metrics(summary_csv: Path) -> dict[str, float]:
    if not summary_csv.is_file():
        return {}
    with summary_csv.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    metrics: dict[str, float] = {"num_configs": float(len(rows))}
    for col, key in (
        ("test_macro_f1", "best_test_macro_f1"),
        ("test_accuracy", "best_test_accuracy"),
    ):
        vals = [float(r[col]) for r in rows if r.get(col) not in (None, "")]
        finite = [v for v in vals if math.isfinite(v)]
        if finite:
            metrics[key] = max(finite)
    return metrics


def _significance_metrics(sig_json: Path) -> dict[str, float]:
    if not sig_json.is_file():
        return {}
    data = json.loads(sig_json.read_text(encoding="utf-8"))
    if data.get("status") != "ok":
        return {}
    metrics: dict[str, float] = {}
    for src, dst in (
        ("friedman_statistic", "friedman_statistic"),
        ("friedman_p_value", "friedman_p_value"),
        ("nemenyi_critical_difference", "nemenyi_critical_difference"),
        ("models", "significance_models"),
        ("blocks", "significance_blocks"),
    ):
        val = data.get(src)
        if isinstance(val, (int, float)) and math.isfinite(val):
            metrics[dst] = float(val)
    return metrics


class MlflowLogger:
    """Logs finished cells under ``experiment``; a no-op when disabled or MLflow is missing."""

    def __init__(self, experiment: str, tracking_uri: str | None, *, enabled: bool = True) -> None:
        self.enabled = bool(enabled and tracking_uri)
        self._mlflow: Any = None
        self._previous: str | None = None
        if not self.enabled:
            return
        if importlib.util.find_spec("mlflow") is None:
            logger.info("MLflow not installed; skipping tracking (`uv sync --group tracking`)")
            self.enabled = False
            return
        import mlflow

        self._mlflow = mlflow
        self._previous = mlflow.get_tracking_uri()
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)

    def log(self, record: dict[str, Any]) -> None:
        if not self.enabled or record.get("status") != "ok":
            return
        mlflow = self._mlflow
        try:
            with mlflow.start_run(run_name=record["cell_id"]):
                mlflow.set_tags(
                    {
                        "stage": "benchmark",
                        "embedder": record["embedder"],
                        "classifier": record["classifier"],
                        "reduction": record["reduction"],
                    }
                )
                mlflow.log_params(
                    {
                        "dim": record["dim"],
                        "seed": record["seed"],
                        "n_trials": record.get("n_trials"),
                        "best_params": json.dumps(record.get("best_params", {}), sort_keys=True),
                    }
                )
                metrics = {
                    k: float(record[k])
                    for k in _METRIC_KEYS
                    if isinstance(record.get(k), (int, float)) and math.isfinite(record[k])
                }
                mlflow.log_metrics(metrics)
                mlflow.log_dict(record, "cell.json")
        except Exception:
            logger.exception("MLflow logging failed for %s", record.get("cell_id"))

    def log_summary(self, records: Sequence[dict[str, Any]]) -> None:
        """One ``summary`` run holding every finished cell as a sortable evaluation table."""
        rows = [r for r in records if r.get("status") == "ok"]
        if not self.enabled or not rows:
            return
        mlflow = self._mlflow
        columns = ("cell_id", "embedder", "classifier", "reduction", "dim", "seed", *_METRIC_KEYS)
        try:
            with mlflow.start_run(run_name="summary"):
                mlflow.set_tag("stage", "benchmark-summary")
                mlflow.log_metric("cells", len(rows))
                mlflow.log_table({c: [r.get(c) for r in rows] for c in columns}, "eval/cells.json")
        except Exception:
            logger.exception("MLflow summary logging failed")

    def log_report(self, run_dir: Path, *, run_name: str | None = None) -> None:
        """Log post-run comparison reports, tables, and figures under a ``report`` run."""
        if not self.enabled:
            return
        reports = [run_dir / name for name in _REPORT_FILES if (run_dir / name).is_file()]
        tables = [run_dir / name for name in _TABLE_FILES if (run_dir / name).is_file()]
        fig_dir = run_dir / "figures"
        plots = sorted(fig_dir.glob("*.png")) if fig_dir.is_dir() else []
        if not (reports or tables or plots):
            return
        mlflow = self._mlflow
        try:
            label = f"report-{run_name}" if run_name else "report"
            tags = {"stage": "benchmark-report"}
            if run_name:
                tags["run_name"] = run_name
            with mlflow.start_run(run_name=label):
                mlflow.set_tags(tags)
                metrics = {
                    **_summary_metrics(run_dir / "summary.csv"),
                    **_significance_metrics(run_dir / "significance.json"),
                }
                if metrics:
                    mlflow.log_metrics(metrics)
                for path in reports:
                    mlflow.log_artifact(str(path))
                for path in tables:
                    mlflow.log_artifact(str(path), artifact_path="tables")
                for path in plots:
                    mlflow.log_artifact(str(path), artifact_path="plots")
        except Exception:
            logger.exception("MLflow report logging failed for %s", run_dir)

    def close(self) -> None:
        if self.enabled and self._previous is not None:
            self._mlflow.set_tracking_uri(self._previous)
