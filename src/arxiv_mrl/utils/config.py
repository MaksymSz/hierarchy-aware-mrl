"""Strict YAML loading; project paths are relative to the explicit repository root."""

import math
import re
from collections.abc import Mapping
from dataclasses import MISSING, Field, asdict, dataclass, field, fields
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import yaml


def safe_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError(f"Unsafe artifact name: {value!r}")
    return value


@dataclass(frozen=True)
class DateWindowConfig:
    """OAI-PMH date filter (inclusive).  Maps to ``date_window:`` in data.yaml."""

    from_date: str  # ISO-8601, e.g. "2019-01-01"
    until_date: str  # ISO-8601, e.g. "2024-12-31"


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
    # Canonical domain list
    domains: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            ["cs", "math", "physics", "stat", "eess", "q-bio", "q-fin", "econ"]
        )
    )
    # Date-windowed harvesting
    date_window: DateWindowConfig | None = None
    per_category_cap: int = 0
    per_domain_target: int = 0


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
    num_heads: int = 4
    ffn_multiplier: float = 8 / 3
    rope_theta: float = 10000.0
    embedding_init_std: float = 1.0  # BiGRU token embeddings; 1.0 = torch default N(0, 1)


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
    grad_clip_norm: float = 1.0
    lr_schedule: str = "constant"  # constant | cosine (both after warmup)
    warmup_ratio: float = 0.0  # share of optimizer steps spent ramping the lr up linearly


@dataclass(frozen=True)
class PretrainConfig:
    """Contrastive pre-training and fine-tuning hand-off; maps to pretrain.yaml."""

    epochs: int = 30
    batch_size: int = 256
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    temperature: float = 0.1
    crop_min_ratio: float = 0.3
    crop_max_ratio: float = 0.8
    disjoint_prob: float = 0.5
    token_dropout: float = 0.15
    token_mask: float = 0.1
    shuffle_window: int = 3
    finetune_freeze_epochs: int = 2
    finetune_encoder_lr_scale: float = 0.1


@dataclass(frozen=True)
class EvaluationConfig:
    """Evaluation widths, linear-probe settings and result locations; maps to evaluation.yaml."""

    dimensions: tuple[int, ...] = (32, 64, 128, 256, 384, 512)
    probe_c: float = 1.0
    probe_max_iter: int = 200
    results_dir: str = "outputs/results"
    embeddings_dir: str = "outputs/embeddings"
    mlflow_experiment: str = "arxiv-mrl"
    plots: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    representation: str
    hierarchy_aware: bool
    active_dimensions: tuple[int, ...]
    head_levels: tuple[str, ...]
    dimension_weights: dict[int, float]
    loss_weights: dict[str, float]
    model_config: str = "model"  # configs/<model_config>.yaml; the encoder this experiment trains


@dataclass(frozen=True)
class ProjectConfig:
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    experiment: ExperimentConfig
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _has_default(f: Field[Any]) -> bool:
    """Return True if a dataclass field has a default value or factory."""
    return f.default is not MISSING or f.default_factory is not MISSING


def section_matches(
    saved: Mapping[str, Any],
    current: Mapping[str, Any],
    section: type[ModelConfig | ExperimentConfig],
) -> bool:
    """Compare a checkpoint's stored config section with the current one.

    Fields added after the checkpoint was written are filled with their defaults, so older
    checkpoints stay loadable.
    """
    defaults = {f.name: f.default for f in fields(section) if f.default is not MISSING}
    return {**defaults, **dict(saved)} == dict(current)


def _section[
    ConfigSection: (
        DataConfig,
        ModelConfig,
        TrainingConfig,
        ExperimentConfig,
        PretrainConfig,
        EvaluationConfig,
    )
](path: Path, cls: type[ConfigSection]) -> ConfigSection:
    with path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping")

    all_fields = fields(cls)
    required_names = {f.name for f in all_fields if not _has_default(f)}
    optional_names = {f.name for f in all_fields if _has_default(f)}
    all_names = required_names | optional_names

    unknown = set(raw) - all_names
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    missing_required = required_names - set(raw)
    if missing_required:
        raise ValueError(f"{path}: missing required keys {sorted(missing_required)}")

    for f in all_fields:
        if f.name not in raw:
            continue  # will use the field default
        val = raw[f.name]
        type_hint = f.metadata.get("type_hint", f.type)
        if type_hint in (
            "tuple[str, ...]",
            "tuple[int, ...]",
            "tuple[float, ...]",
            tuple[str, ...],
            tuple[int, ...],
            tuple[float, ...],
        ):
            if not isinstance(val, list):
                raise ValueError(f"{path}: {f.name} must be a list")
            raw[f.name] = tuple(val)
        elif f.name == "date_window" and isinstance(val, dict):
            dw: dict[str, str] = {}
            dw["from_date"] = str(val.get("from", val.get("from_date", "")))
            dw["until_date"] = str(val.get("until", val.get("until_date", "")))
            if not dw["from_date"] or not dw["until_date"]:
                raise ValueError(f"{path}: date_window must have 'from' and 'until' keys")
            raw[f.name] = DateWindowConfig(**dw)

    kwargs = {f.name: raw[f.name] for f in all_fields if f.name in raw}
    return cls(**kwargs)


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


_NO_EXPERIMENT = ExperimentConfig(
    name="",
    representation="fixed",
    hierarchy_aware=False,
    active_dimensions=(512,),
    head_levels=("category",),
    dimension_weights={512: 1.0},
    loss_weights={"category": 1.0, "hierarchy": 0.0},
)


def load_config(
    root: Path, experiment: str | None = "baseline", model: str | None = None
) -> ProjectConfig:
    """Load all four sections and reject unsupported/incompatible settings.

    The model file is ``model`` if given, else the experiment's ``model_config``.
    ``experiment=None`` skips ``configs/experiments/`` entirely, for the data stages, which only
    read ``config.data``. This validates architecture, not the existence of future datasets or
    checkpoints.
    """
    folder = root / "configs"
    experiment_section = (
        _NO_EXPERIMENT
        if experiment is None
        else _section(folder / "experiments" / f"{safe_name(experiment)}.yaml", ExperimentConfig)
    )
    model_file = safe_name(model if model is not None else experiment_section.model_config)
    pretrain_path = folder / "pretrain.yaml"
    evaluation_path = folder / "evaluation.yaml"
    config = ProjectConfig(
        _section(folder / "data.yaml", DataConfig),
        _section(folder / f"{model_file}.yaml", ModelConfig),
        _section(folder / "training.yaml", TrainingConfig),
        experiment_section,
        _section(pretrain_path, PretrainConfig) if pretrain_path.exists() else PretrainConfig(),
        _section(evaluation_path, EvaluationConfig)
        if evaluation_path.exists()
        else EvaluationConfig(),
    )
    d, m, t, e = config.data, config.model, config.training, config.experiment
    _require(e.name == (experiment or ""), "Experiment name must match its file")
    _require(d.source == "arxiv_oai", "Only the planned arXiv OAI source is supported")
    _require(
        _integer(d.target_papers) and 1_000 <= d.target_papers <= 250_000,
        "target_papers must be between 1000 and 250000",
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
        m.encoder in ("bigru_attention", "transformer")
        and m.pretrained is False
        and m.classifier == "linear",
        "Use a scratch bigru_attention or transformer encoder and linear classifiers",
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
        _number(m.embedding_init_std) and m.embedding_init_std > 0,
        "embedding_init_std must be positive",
    )
    if m.encoder == "transformer":
        _require(
            _integer(m.num_heads)
            and m.hidden_dim % m.num_heads == 0
            and (m.hidden_dim // m.num_heads) % 2 == 0,
            "num_heads must divide hidden_dim and leave an even head dimension (RoPE)",
        )
        _require(
            _number(m.ffn_multiplier)
            and m.ffn_multiplier > 0
            and _number(m.rope_theta)
            and m.rope_theta > 0,
            "ffn_multiplier and rope_theta must be positive",
        )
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
    p = config.pretrain
    _require(
        _integer(p.epochs) and _integer(p.batch_size, 2) and _integer(p.finetune_freeze_epochs, 0),
        "pretrain epochs, batch_size (>= 2) and finetune_freeze_epochs must be integers",
    )
    _require(
        _number(p.learning_rate)
        and p.learning_rate > 0
        and _number(p.weight_decay)
        and _number(p.temperature)
        and p.temperature > 0
        and _number(p.finetune_encoder_lr_scale)
        and p.finetune_encoder_lr_scale > 0,
        "Invalid pretrain optimizer, temperature or fine-tuning scale",
    )
    _require(
        _number(p.crop_min_ratio)
        and _number(p.crop_max_ratio)
        and 0 < p.crop_min_ratio <= p.crop_max_ratio <= 1,
        "need 0 < crop_min_ratio <= crop_max_ratio <= 1",
    )
    _require(
        all(_number(x) and x < 1 for x in (p.token_dropout, p.token_mask))
        and p.token_dropout + p.token_mask < 1,
        "token_dropout and token_mask must be in [0, 1) and sum to less than 1",
    )
    _require(_number(p.disjoint_prob) and p.disjoint_prob <= 1, "disjoint_prob must be in [0, 1]")
    _require(_integer(p.shuffle_window, 0), "shuffle_window must be a non-negative integer")
    _require(_number(t.grad_clip_norm) and t.grad_clip_norm > 0, "grad_clip_norm must be positive")
    _require(t.lr_schedule in ("constant", "cosine"), "lr_schedule must be constant or cosine")
    _require(_number(t.warmup_ratio) and t.warmup_ratio < 1, "warmup_ratio must be in [0, 1)")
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
    ev = config.evaluation
    _require(
        bool(ev.dimensions)
        and all(_integer(x) and x <= m.embedding_dim for x in ev.dimensions)
        and tuple(sorted(set(ev.dimensions))) == ev.dimensions,
        "evaluation dimensions must be unique, ascending and at most the embedding width",
    )
    _require(
        _number(ev.probe_c)
        and ev.probe_c > 0
        and _integer(ev.probe_max_iter)
        and bool(ev.mlflow_experiment),
        "Invalid probe settings or MLflow experiment name",
    )
    for path in (
        d.raw_dir,
        d.interim_dir,
        d.processed_dir,
        d.taxonomy_file,
        t.output_dir,
        ev.results_dir,
        ev.embeddings_dir,
    ):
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
    _require(
        bool(d.domains) and all(isinstance(dom, str) for dom in d.domains),
        "domains must be a non-empty list of strings",
    )
    if d.date_window is not None:
        _iso = re.compile(r"^\d{4}-\d{2}-\d{2}$")
        _require(
            _iso.match(d.date_window.from_date) is not None
            and _iso.match(d.date_window.until_date) is not None
            and d.date_window.from_date <= d.date_window.until_date,
            "date_window.from and date_window.until must be ISO-8601 dates with from ≤ until",
        )
    _require(
        _integer(d.per_category_cap, 0) and _integer(d.per_domain_target, 0),
        "per_category_cap and per_domain_target must be non-negative integers",
    )
    return config
