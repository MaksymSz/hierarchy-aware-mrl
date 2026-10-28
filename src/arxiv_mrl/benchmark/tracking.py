"""Optional MLflow logging of benchmark cells (one run per cell); never fails a cell."""

from __future__ import annotations

import importlib.util
import json
import logging
import math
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
        except Exception:
            logger.exception("MLflow logging failed for %s", record.get("cell_id"))

    def close(self) -> None:
        if self.enabled and self._previous is not None:
            self._mlflow.set_tracking_uri(self._previous)
