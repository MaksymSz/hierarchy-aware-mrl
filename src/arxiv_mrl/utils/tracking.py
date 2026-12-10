"""Run metadata shared by every MLflow-tracked stage: params, provenance tags, config files."""

import importlib.util
import json
import logging
import math
from collections.abc import Iterator, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from arxiv_mrl.data.fingerprint import get_git_sha
from arxiv_mrl.utils.config import ProjectConfig

logger = logging.getLogger(__name__)

_MAX_PARAM_CHARS = 500  # MLflow's default parameter value limit
_PARAM_BATCH = 100  # MLflow's per-call parameter limit
_PROVENANCE_TAGS = ("dataset_fingerprint", "taxonomy_version", "taxonomy_source", "init_from")


def mlflow_installed() -> bool:
    return importlib.util.find_spec("mlflow") is not None


def tracking_uri(root: Path, config: ProjectConfig) -> str:
    return (root / config.training.output_dir / "mlruns").resolve().as_uri()


def flatten_params(value: Any, prefix: str = "") -> dict[str, Any]:  # noqa: ANN401
    """Nested config -> flat ``a.b.c`` keys; sequences become strings."""
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            out.update(flatten_params(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: str(value) if isinstance(value, (tuple, list)) else value}


def param_batches(params: Mapping[str, Any]) -> Iterator[dict[str, str]]:
    """MLflow-safe parameter chunks: string values capped in length and count per call."""
    items = [(k, str(v)[:_MAX_PARAM_CHARS]) for k, v in params.items() if v is not None]
    for start in range(0, len(items), _PARAM_BATCH):
        yield dict(items[start : start + _PARAM_BATCH])


def provenance_tags(root: Path, provenance: Mapping[str, Any]) -> dict[str, str]:
    """Git SHA of the running code plus the dataset/taxonomy identity a run was built on."""
    sha = get_git_sha(root)
    tags: dict[str, str] = {"git_sha": sha} if sha else {}
    for key in _PROVENANCE_TAGS:
        if provenance.get(key) is not None:
            tags[key] = str(provenance[key])
    recorded = provenance.get("git_sha")
    if recorded and recorded != sha:
        tags["train_git_sha"] = str(recorded)
    return tags


def config_files(root: Path, experiment: str | None) -> list[Path]:
    """Top-level YAML configs plus the chosen experiment's file, as used by ``load_config``."""
    configs = root / "configs"
    files = sorted(configs.glob("*.yaml"))
    if experiment:
        files.append(configs / "experiments" / f"{experiment}.yaml")
    return [f for f in files if f.is_file()]


def log_run_metadata(
    root: Path,
    config: ProjectConfig,
    provenance: Mapping[str, Any],
    *,
    log_params: bool = True,
) -> None:
    """Log params, provenance tags and config YAMLs to the active fluent MLflow run."""
    import mlflow

    if log_params:
        for batch in param_batches(flatten_params(config.to_dict())):
            mlflow.log_params(batch)
    mlflow.set_tags({"experiment": config.experiment.name, **provenance_tags(root, provenance)})
    for path in config_files(root, config.experiment.name):
        mlflow.log_artifact(str(path), artifact_path="configs")


def log_data_run(root: Path, config: ProjectConfig) -> bool:
    """Record preprocessing row counts and vocabulary/label sizes as a ``stage=data`` run."""
    if not mlflow_installed():
        logger.info("MLflow not installed; skipping tracking (`uv sync --group tracking`)")
        return False
    import mlflow

    stats = preprocessing_stats(root, config)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri(root, config))
    try:
        mlflow.set_experiment(config.evaluation.mlflow_experiment)
        with mlflow.start_run(run_name="preprocess"):
            mlflow.set_tag("stage", "data")
            for batch in param_batches(flatten_params(asdict(config.data), "data")):
                mlflow.log_params(batch)
            mlflow.log_metrics(stats)
            mlflow.set_tags(provenance_tags(root, {}))
            processed = root / config.data.processed_dir
            for name in ("cleaning_report.json", "label_report.json", "views_report.json"):
                if (processed / name).is_file():
                    mlflow.log_artifact(str(processed / name), artifact_path="reports")
            for path in config_files(root, config.experiment.name):
                mlflow.log_artifact(str(path), artifact_path="configs")
    finally:
        mlflow.set_tracking_uri(previous)
    return True


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def preprocessing_stats(root: Path, config: ProjectConfig) -> dict[str, float]:
    """Numeric counters read from the artifacts the preprocessing steps already write."""
    interim, processed = root / config.data.interim_dir, root / config.data.processed_dir
    stats: dict[str, float] = {}

    cleaning = _read_json(processed / "cleaning_report.json")
    stats["rows/cleaning_in"] = cleaning.get("n_in", math.nan)
    stats["rows/cleaning_out"] = cleaning.get("n_out", math.nan)
    dedup = _read_json(interim / "dedup" / "meta.json")
    stats["rows/dedup_in"] = dedup.get("input_rows", math.nan)
    stats["rows/dedup_out"] = dedup.get("output_rows", math.nan)
    split_counts = _read_json(processed / "split" / "meta.json").get("row_counts", {})
    for name, count in split_counts.items():
        stats[f"rows/split_{name}"] = count
    vocab = processed / "vocabulary.txt"
    if vocab.is_file():
        stats["vocab/size"] = sum(1 for _ in vocab.open(encoding="utf-8"))
    for level, mapping in _read_json(processed / "label_maps.json").items():
        stats[f"labels/{level}"] = len(mapping)
    for view, report in _read_json(processed / "views_report.json").items():
        for key in ("vocab_size", "mean_length", "oov_rate"):
            if isinstance(report, dict) and key in report:
                stats[f"views/{view}/{key}"] = report[key]

    return {
        k: float(v) for k, v in stats.items() if isinstance(v, (int, float)) and math.isfinite(v)
    }
