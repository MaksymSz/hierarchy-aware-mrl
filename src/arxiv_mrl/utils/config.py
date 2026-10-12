"""Strict YAML loading; project paths are relative to the explicit repository root."""

import math
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import yaml


def safe_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError(f"Unsafe artifact name: {value!r}")
    return value


@dataclass(frozen=True)
class DataConfig:
    source: str
    metadata_url: str
    target_papers: int
    raw_dir: str
    interim_dir: str
    processed_dir: str
    taxonomy_file: str
    task: str
    text_fields: tuple[str, ...]
    split_strategy: str
    split_ratios: tuple[float, ...]
    date_field: str
    deduplication: tuple[str, ...]
    max_tokens: int
    min_token_frequency: int


@dataclass(frozen=True)
class ModelConfig:
    encoder: str
    pretrained: bool
    token_embedding_dim: int
    hidden_dim: int
    num_layers: int
    dropout: float
    embedding_dim: int
    matryoshka_dimensions: tuple[int, ...]
    classifier: str


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    deterministic: bool
    device: str
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    num_workers: int
    loss: str
    output_dir: str
    checkpoint_metric: str
    metrics: tuple[str, ...]
    retrieval_k: tuple[int, ...]


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    representation: str
    hierarchy_aware: bool
    active_dimensions: tuple[int, ...]
    head_levels: tuple[str, ...]
    dimension_weights: dict[int, float]
    loss_weights: dict[str, float]


@dataclass(frozen=True)
class ProjectConfig:
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    experiment: ExperimentConfig

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _section[ConfigSection: (DataConfig, ModelConfig, TrainingConfig, ExperimentConfig)](
    path: Path, cls: type[ConfigSection]
) -> ConfigSection:
    with path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    expected = {field.name for field in fields(cls)}
    if set(raw) != expected:
        raise ValueError(f"{path}: missing {expected - set(raw)}, unknown {set(raw) - expected}")
    for field in fields(cls):
        if field.type in (tuple[str, ...], tuple[int, ...], tuple[float, ...]):
            if not isinstance(raw[field.name], list):
                raise ValueError(f"{path}: {field.name} must be a list")
            raw[field.name] = tuple(raw[field.name])
    return cls(**raw)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _integer(value: object, minimum: int = 1) -> bool:
    return type(value) is int and value >= minimum


def _number(value: object, minimum: float = 0) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= minimum
    )


def load_config(root: Path, experiment: str = "baseline") -> ProjectConfig:
    """Load all four sections and reject unsupported/incompatible settings.

    This validates architecture, not the existence of future datasets or checkpoints.
    """
    folder = root / "configs"
    config = ProjectConfig(
        _section(folder / "data.yaml", DataConfig),
        _section(folder / "model.yaml", ModelConfig),
        _section(folder / "training.yaml", TrainingConfig),
        _section(folder / "experiments" / f"{safe_name(experiment)}.yaml", ExperimentConfig),
    )
    d, m, t, e = config.data, config.model, config.training, config.experiment
    _require(e.name == experiment, "Experiment name must match its file")
    _require(d.source == "arxiv_oai", "Only the planned arXiv OAI source is supported")
    _require(
        _integer(d.target_papers) and 150_000 <= d.target_papers <= 250_000,
        "target_papers must be between 150000 and 250000",
    )
    _require(d.task == "primary_category", "Main task must use primary categories")
    _require(d.text_fields == ("title", "abstract"), "Use title and abstract")
    _require(
        d.split_strategy == "chronological" and d.date_field == "submitted_at",
        "Split on original submission date",
    )
    _require(
        len(d.split_ratios) == 3
        and all(_number(x) and x > 0 for x in d.split_ratios)
        and math.isclose(sum(d.split_ratios), 1.0),
        "Split ratios must be positive and sum to 1",
    )
    _require(
        d.deduplication == ("arxiv_id_without_version", "normalized_text_hash"),
        "Deduplicate versions and content before splitting",
    )
    _require(
        all(_integer(x) for x in (d.max_tokens, d.min_token_frequency)),
        "Token settings must be positive integers",
    )
    _require(
        m.encoder == "bigru_attention" and m.pretrained is False and m.classifier == "linear",
        "Use a scratch BiGRU attention encoder and linear classifiers",
    )
    _require(
        all(
            _integer(x)
            for x in (m.token_embedding_dim, m.hidden_dim, m.num_layers, m.embedding_dim)
        ),
        "Model dimensions must be positive integers",
    )
    _require(_number(m.dropout) and m.dropout < 1, "dropout must be in [0, 1)")
    _require(
        all(_integer(x) for x in m.matryoshka_dimensions)
        and m.matryoshka_dimensions == (32, 64, 128, 256, 512)
        and m.embedding_dim == 512,
        "Matryoshka dimensions must be 32, 64, 128, 256, 512 with maximum width 512",
    )
    _require(e.representation in ("fixed", "matryoshka"), "Unknown representation")
    _require(type(e.hierarchy_aware) is bool, "hierarchy_aware must be boolean")
    _require(
        bool(e.active_dimensions)
        and all(_integer(x) and x in m.matryoshka_dimensions for x in e.active_dimensions)
        and tuple(sorted(set(e.active_dimensions))) == e.active_dimensions,
        "Active dimensions must be unique, ascending Matryoshka widths",
    )
    _require(
        len(e.active_dimensions) == 1
        if e.representation == "fixed"
        else len(e.active_dimensions) > 1,
        "Representation and active dimensions disagree",
    )
    _require(
        e.head_levels == (("group", "archive", "category") if e.hierarchy_aware else ("category",)),
        "Head levels disagree with hierarchy setting",
    )
    _require(
        isinstance(e.dimension_weights, dict)
        and all(type(key) is int for key in e.dimension_weights)
        and set(e.dimension_weights) == set(e.active_dimensions)
        and all(_number(x) and x > 0 for x in e.dimension_weights.values()),
        "Supply a positive weight for every active dimension",
    )
    _require(
        isinstance(e.loss_weights, dict)
        and set(e.loss_weights) == set(e.head_levels) | {"hierarchy"}
        and all(_number(x) for x in e.loss_weights.values())
        and e.loss_weights["category"] > 0,
        "Invalid loss weights",
    )
    _require(
        e.hierarchy_aware or e.loss_weights["hierarchy"] == 0,
        "Flat experiments cannot use hierarchy loss",
    )
    _require(_integer(t.seed, 0) and t.seed < 2**32, "seed must be in [0, 2**32)")
    _require(type(t.deterministic) is bool, "deterministic must be boolean")
    _require(t.device in ("cpu", "cuda", "mps"), "Unsupported device")
    _require(
        all(_integer(x) for x in (t.batch_size, t.epochs)) and _integer(t.num_workers, 0),
        "Invalid batch size, epoch count or worker count",
    )
    _require(
        _number(t.learning_rate) and t.learning_rate > 0 and _number(t.weight_decay),
        "Invalid optimizer settings",
    )
    _require(t.loss == "cross_entropy", "Only the planned cross_entropy loss is supported")
    _require(
        t.metrics == ("accuracy", "macro_f1", "micro_f1", "hierarchical_consistency"),
        "Configure all required classification metrics",
    )
    _require(t.checkpoint_metric in t.metrics, "Checkpoint metric must be evaluated")
    _require(
        bool(t.retrieval_k) and all(_integer(x) for x in t.retrieval_k),
        "retrieval_k must contain positive integers",
    )
    for path in (d.raw_dir, d.interim_dir, d.processed_dir, d.taxonomy_file, t.output_dir):
        _require(
            isinstance(path, str)
            and bool(path)
            and not PureWindowsPath(path).anchor
            and not PurePosixPath(path).anchor
            and ".." not in PureWindowsPath(path).parts,
            "Artifact paths must be relative to root",
        )
    _require(
        isinstance(d.metadata_url, str) and d.metadata_url.startswith("https://"),
        "Metadata endpoint must use HTTPS",
    )
    return config
