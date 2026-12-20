"""Strict loader for ``configs/benchmark.yaml`` (the embedder x dimension x classifier grid)."""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from arxiv_mrl.benchmark.classifiers import CLASSIFIERS

REDUCTIONS = ("prefix", "pca")
TUNING_METHODS = ("none", "grid", "random")
CLASS_WEIGHTINGS = ("none", "balanced")
TUNING_METRICS = ("macro_f1", "accuracy")
CKPT_PREFIX = "ckpt:"
ADAPTER_PREFIX = "adapter:"

NESTED_BY_DEFAULT = {"bow_svd": True, "tfidf_svd": True, "w2v": False, "minilm": False}
DEFAULT_NATIVE_DIM = {"minilm": 384}
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _check_label(value: str, what: str) -> str:
    if not isinstance(value, str) or not _LABEL.fullmatch(value):
        raise ValueError(f"{what} {value!r} must match [A-Za-z0-9][A-Za-z0-9_.-]*")
    return value


@dataclass(frozen=True)
class EmbedderSpec:
    """One embedding model: a registry key, ``ckpt:<exp>`` or ``adapter:<base>:<exp>``."""

    name: str
    label: str
    view: str = "raw"
    params: dict[str, Any] = field(default_factory=dict)
    nested: bool | None = None  # None -> registry default / checkpoint representation

    @property
    def is_checkpoint(self) -> bool:
        return self.name.startswith(CKPT_PREFIX)

    @property
    def is_adapter(self) -> bool:
        return self.name.startswith(ADAPTER_PREFIX)

    @property
    def experiment(self) -> str:
        return self.name[len(CKPT_PREFIX) :]

    @property
    def adapter_base(self) -> str:
        """Label of the base embedding the adapter is trained on (``adapter:<base>:<exp>``)."""
        return self.name[len(ADAPTER_PREFIX) :].split(":")[0]

    @property
    def adapter_experiment(self) -> str:
        return self.name[len(ADAPTER_PREFIX) :].split(":")[1]

    @property
    def family(self) -> str:
        if self.is_adapter:
            return "adapters"
        return "encoders" if self.is_checkpoint else "baselines"

    def default_dim(self) -> int:
        base = self.adapter_base if self.is_adapter else self.name
        return DEFAULT_NATIVE_DIM.get(base, 512)

    def is_nested(self, native: bool | None = None) -> bool:
        """Config override first, then what the embedding artifact reports, then the default."""
        if self.nested is not None:
            return self.nested
        if native is not None:
            return native
        if self.is_adapter:
            return "mrl" in self.adapter_experiment  # mrl and hierarchy_mrl train nested widths
        return NESTED_BY_DEFAULT.get(self.name, False)


@dataclass(frozen=True)
class ClassifierSpec:
    name: str
    label: str
    params: dict[str, Any] = field(default_factory=dict)
    search: dict[str, list[Any]] = field(default_factory=dict)
    max_train_samples: int | None = None


@dataclass(frozen=True)
class TuningConfig:
    method: str = "random"
    max_trials: int = 8
    metric: str = "macro_f1"
    max_cell_minutes: float | None = None


@dataclass(frozen=True)
class BenchmarkConfig:
    run_name: str
    dimensions: tuple[int, ...]
    seeds: tuple[int, ...]
    reductions: tuple[str, ...]
    embedders: tuple[EmbedderSpec, ...]
    classifiers: tuple[ClassifierSpec, ...]
    tuning: TuningConfig = field(default_factory=TuningConfig)
    class_weighting: str = "balanced"
    n_jobs: int = -1
    retrieval: bool = True
    retrieval_k: tuple[int, ...] = (1, 5, 10)
    tracking: bool = True
    mlflow_experiment: str = "arxiv-mrl-benchmark"
    results_dir: str = "outputs/benchmark"
    run_root: str | None = None

    def run_dir(self, root: Path) -> Path:
        if self.run_root:
            return root / self.run_root / "benchmark"
        return root / self.results_dir / self.run_name

    def embedder(self, label: str) -> EmbedderSpec:
        for spec in self.embedders:
            if spec.label == label:
                return spec
        raise KeyError(f"Unknown embedder label {label!r}")

    def classifier(self, label: str) -> ClassifierSpec:
        for spec in self.classifiers:
            if spec.label == label:
                return spec
        raise KeyError(f"Unknown classifier label {label!r}")


_TOP_KEYS = {
    "run_name",
    "dimensions",
    "seeds",
    "reductions",
    "embedders",
    "classifiers",
    "tuning",
    "class_weighting",
    "n_jobs",
    "retrieval",
    "retrieval_k",
    "tracking",
    "mlflow_experiment",
    "results_dir",
}


def _only_keys(raw: dict[str, Any], allowed: set[str], where: str) -> None:
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")


def _embedder(raw: Any) -> EmbedderSpec:
    if not isinstance(raw, dict) or "name" not in raw:
        raise ValueError(f"Each embedder needs a 'name': {raw!r}")
    _only_keys(raw, {"name", "label", "view", "params", "nested"}, "embedder")
    name = str(raw["name"])
    if name.startswith(CKPT_PREFIX):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name[len(CKPT_PREFIX) :]):
            raise ValueError(f"Bad checkpoint embedder {name!r}; use ckpt:<experiment>")
        default_label = "ckpt_" + name[len(CKPT_PREFIX) :]
    elif name.startswith(ADAPTER_PREFIX):
        parts = name[len(ADAPTER_PREFIX) :].split(":")
        if len(parts) != 2 or not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", p) for p in parts):
            raise ValueError(f"Bad adapter embedder {name!r}; use adapter:<base>:<experiment>")
        default_label = f"adapt_{parts[0]}_{parts[1]}"
    else:
        from arxiv_mrl.embeddings.registry import EMBEDDERS

        if name not in EMBEDDERS:
            raise ValueError(f"Unknown embedder {name!r}; choose from {EMBEDDERS} or ckpt:<exp>")
        default_label = name
    params = raw.get("params") or {}
    if not isinstance(params, dict):
        raise ValueError(f"embedder {name}: params must be a mapping")
    nested = raw.get("nested")
    if nested is not None and not isinstance(nested, bool):
        raise ValueError(f"embedder {name}: nested must be a boolean")
    return EmbedderSpec(
        name=name,
        label=_check_label(str(raw.get("label", default_label)), "embedder label"),
        view=_check_label(str(raw.get("view", "raw")), "view"),
        params=dict(params),
        nested=nested,
    )


def _classifier(raw: Any) -> ClassifierSpec:
    if not isinstance(raw, dict) or "name" not in raw:
        raise ValueError(f"Each classifier needs a 'name': {raw!r}")
    _only_keys(raw, {"name", "label", "params", "search", "max_train_samples"}, "classifier")
    name = str(raw["name"])
    if name not in CLASSIFIERS:
        raise ValueError(f"Unknown classifier {name!r}; choose from {sorted(CLASSIFIERS)}")
    search = raw.get("search") or {}
    if not isinstance(search, dict) or not all(
        isinstance(v, list) and v for v in search.values()
    ):
        raise ValueError(f"classifier {name}: search must map parameters to non-empty lists")
    params = raw.get("params") or {}
    if not isinstance(params, dict):
        raise ValueError(f"classifier {name}: params must be a mapping")
    overlap = set(params) & set(search)
    if overlap:
        raise ValueError(f"classifier {name}: {sorted(overlap)} in both params and search")
    cap = raw.get("max_train_samples")
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError(f"classifier {name}: max_train_samples must be a positive integer")
    return ClassifierSpec(
        name=name,
        label=_check_label(str(raw.get("label", name)), "classifier label"),
        params=dict(params),
        search={k: list(v) for k, v in search.items()},
        max_train_samples=cap,
    )


def parse_benchmark_config(raw: Any) -> BenchmarkConfig:
    """Validate a parsed YAML mapping and build the frozen config."""
    if not isinstance(raw, dict):
        raise ValueError("benchmark config: expected a YAML mapping")
    _only_keys(raw, _TOP_KEYS, "benchmark config")
    for key in ("dimensions", "seeds", "embedders", "classifiers"):
        if key not in raw or not isinstance(raw[key], list) or not raw[key]:
            raise ValueError(f"benchmark config: {key!r} must be a non-empty list")

    dims = tuple(raw["dimensions"])
    if not all(type(d) is int and d > 0 for d in dims) or dims != tuple(sorted(set(dims))):
        raise ValueError("dimensions must be unique, ascending positive integers")
    seeds = tuple(raw["seeds"])
    if not all(type(s) is int and 0 <= s < 2**32 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique integers in [0, 2**32)")
    reductions = tuple(raw.get("reductions", ["prefix"]))
    if not reductions or not set(reductions) <= set(REDUCTIONS) or len(set(reductions)) != len(
        reductions
    ):
        raise ValueError(f"reductions must be unique values from {REDUCTIONS}")

    embedders = tuple(_embedder(e) for e in raw["embedders"])
    classifiers = tuple(_classifier(c) for c in raw["classifiers"])
    for group, what in ((embedders, "embedder"), (classifiers, "classifier")):
        labels = [item.label for item in group]
        if len(set(labels)) != len(labels):
            raise ValueError(f"{what} labels must be unique: {labels}")

    tuning_raw = raw.get("tuning") or {}
    _only_keys(tuning_raw, {"method", "max_trials", "metric", "max_cell_minutes"}, "tuning")
    tuning = TuningConfig(**tuning_raw)
    if tuning.method not in TUNING_METHODS:
        raise ValueError(f"tuning.method must be one of {TUNING_METHODS}")
    if tuning.metric not in TUNING_METRICS:
        raise ValueError(f"tuning.metric must be one of {TUNING_METRICS}")
    if type(tuning.max_trials) is not int or tuning.max_trials < 1:
        raise ValueError("tuning.max_trials must be a positive integer")
    budget = tuning.max_cell_minutes
    if budget is not None and (
        isinstance(budget, bool) or not isinstance(budget, (int, float)) or budget <= 0
    ):
        raise ValueError("tuning.max_cell_minutes must be positive or null")

    weighting = raw.get("class_weighting", "balanced")
    if weighting not in CLASS_WEIGHTINGS:
        raise ValueError(f"class_weighting must be one of {CLASS_WEIGHTINGS}")
    n_jobs = raw.get("n_jobs", -1)
    if type(n_jobs) is not int or n_jobs == 0:
        raise ValueError("n_jobs must be a non-zero integer (-1 = all cores)")
    ks = tuple(raw.get("retrieval_k", [1, 5, 10]))
    if not ks or not all(type(k) is int and k > 0 for k in ks):
        raise ValueError("retrieval_k must contain positive integers")
    for flag in ("retrieval", "tracking"):
        if flag in raw and type(raw[flag]) is not bool:
            raise ValueError(f"{flag} must be a boolean")
    results_dir = str(raw.get("results_dir", "outputs/benchmark"))
    if Path(results_dir).is_absolute() or ".." in Path(results_dir).parts:
        raise ValueError("results_dir must be relative to the repository root")

    return BenchmarkConfig(
        run_name=_check_label(str(raw.get("run_name", "default")), "run_name"),
        dimensions=dims,
        seeds=seeds,
        reductions=reductions,
        embedders=embedders,
        classifiers=classifiers,
        tuning=tuning,
        class_weighting=weighting,
        n_jobs=n_jobs,
        retrieval=bool(raw.get("retrieval", True)),
        retrieval_k=ks,
        tracking=bool(raw.get("tracking", True)),
        mlflow_experiment=str(raw.get("mlflow_experiment", "arxiv-mrl-benchmark")),
        results_dir=results_dir,
    )


def load_benchmark_config(
    root: Path, path: Path | str | None = None, run_root: str | None = None
) -> BenchmarkConfig:
    """Load ``configs/benchmark.yaml`` (or ``path``, relative to ``root``).

    ``run_root`` (``outputs/<run_id>``) puts the results in ``<run_root>/benchmark``,
    overriding ``results_dir``/``run_name``.
    """
    target = Path(path) if path is not None else Path("configs/benchmark.yaml")
    if not target.is_absolute():
        target = root / target
    if not target.is_file():
        raise FileNotFoundError(f"Benchmark config not found: {target}")
    with target.open(encoding="utf-8") as stream:
        return dataclasses.replace(parse_benchmark_config(yaml.safe_load(stream)), run_root=run_root)
