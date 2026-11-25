"""MLflow logging of evaluation results; optional, like the trainer's logger."""

import importlib.util
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from arxiv_mrl.utils.config import ProjectConfig
from arxiv_mrl.utils.tracking import log_run_metadata, tracking_uri

logger = logging.getLogger(__name__)


def flatten_metrics(widths: dict[str, Any]) -> dict[str, float]:
    """Nested per-width metrics -> flat MLflow keys.

    Width 64's ``retrieval.precision@1`` becomes ``test/d64/retrieval/precision_at_1``.
    Non-numeric values (e.g. the classifier source) are dropped; "@" is not a legal MLflow key
    character.
    """
    flat: dict[str, float] = {}

    def walk(prefix: str, node: dict[str, Any]) -> None:
        for key, value in node.items():
            name = f"{prefix}/{str(key).replace('@', '_at_')}"
            if isinstance(value, dict):
                walk(name, value)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                if math.isfinite(value):
                    flat[name] = float(value)

    for dim, entry in widths.items():
        walk(f"test/d{dim}", entry)
    return flat


def log_to_mlflow(
    results: dict[str, Any],
    artifact: Path,
    root: Path,
    config: ProjectConfig,
    plots: Sequence[Path] = (),
    provenance: Mapping[str, Any] | None = None,
) -> bool:
    """Log test metrics (one ``mlflow.log_metrics`` call), metrics.json, plots and run metadata.

    ``provenance`` (defaults to ``results["provenance"]``) supplies the dataset/taxonomy tags.
    """
    if importlib.util.find_spec("mlflow") is None:
        logger.info("MLflow not installed; skipping tracking (`uv sync --group tracking`)")
        return False
    import mlflow

    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri(root, config))
    try:
        mlflow.set_experiment(config.evaluation.mlflow_experiment)
        with mlflow.start_run(run_name=f"eval-{results['model']}"):
            mlflow.set_tags(
                {
                    "stage": "evaluate",
                    "model": results["model"],
                    "model_family": results["model_family"],
                }
            )
            metrics = flatten_metrics(results["widths"])
            metrics["test/latency_us_per_paper"] = float(results["latency_us_per_paper"])
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(artifact))
            log_run_metadata(root, config, provenance or results.get("provenance", {}))
            for plot in plots:
                mlflow.log_artifact(str(plot), artifact_path="plots")
    finally:
        mlflow.set_tracking_uri(previous)
    return True
