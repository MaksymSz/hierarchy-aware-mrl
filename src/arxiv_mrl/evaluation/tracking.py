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


def _flatten(prefix: str, node: dict[str, Any], flat: dict[str, float]) -> None:
    for key, value in node.items():
        name = f"{prefix}/{str(key).replace('@', '_at_')}"
        if isinstance(value, dict):
            _flatten(name, value, flat)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            if math.isfinite(value):
                flat[name] = float(value)


def flatten_metrics(widths: dict[str, Any]) -> dict[str, float]:
    """Nested per-width metrics -> flat MLflow keys.

    Width 64's ``retrieval.precision@1`` becomes ``test/d64/retrieval/precision_at_1``.
    Non-numeric values (e.g. the classifier source) are dropped; "@" is not a legal MLflow key
    character.
    """
    flat: dict[str, float] = {}
    for dim, entry in widths.items():
        _flatten(f"test/d{dim}", entry, flat)
    return flat


def width_table(widths: dict[str, Any]) -> dict[str, list[Any]]:
    """One row per embedding width (ascending), one column per numeric metric (None if absent)."""
    rows: list[dict[str, Any]] = []
    for dim in sorted(widths, key=int):
        flat: dict[str, float] = {}
        _flatten("", widths[dim], flat)
        rows.append({"dim": int(dim), **{k.lstrip("/"): v for k, v in flat.items()}})
    columns = list(dict.fromkeys(key for row in rows for key in row))
    return {column: [row.get(column) for row in rows] for column in columns}


def log_to_mlflow(
    results: dict[str, Any],
    artifact: Path,
    root: Path,
    config: ProjectConfig,
    plots: Sequence[Path] = (),
    provenance: Mapping[str, Any] | None = None,
    category_f1: Mapping[str, Sequence[Any]] | None = None,
    checkpoint: Path | None = None,
) -> bool:
    """Log test metrics (one ``mlflow.log_metrics`` call), metrics.json, plots and run metadata.

    Also logs the per-width results table (and ``category_f1``, if given) as evaluation tables,
    and the trained ``checkpoint`` under ``model/``.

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
            mlflow.log_table(width_table(results["widths"]), "eval/width_results.json")
            if category_f1:
                mlflow.log_table(dict(category_f1), "eval/per_category_f1.json")
            if checkpoint is not None:
                mlflow.log_artifact(str(checkpoint), artifact_path="model")
            log_run_metadata(root, config, provenance or results.get("provenance", {}))
            for plot in plots:
                mlflow.log_artifact(str(plot), artifact_path="plots")
    finally:
        mlflow.set_tracking_uri(previous)
    return True
