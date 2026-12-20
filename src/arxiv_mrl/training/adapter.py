"""Train lightweight adapters on cached base embeddings and store the adapted embeddings.

Driven by a benchmark config: every ``adapter:<base>:<experiment>`` embedder is trained with that
experiment's losses (baseline / mrl / hierarchical / hierarchy_mrl) on the *train* split of the
base embedding, the best epoch is picked on the *validation* loss, and the resulting train/val/test
embeddings are written to the run's embedding store, where the normal benchmark grid scores them.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import shutil
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor

from arxiv_mrl.benchmark.config import BenchmarkConfig, EmbedderSpec
from arxiv_mrl.benchmark.embedding_store import (
    SPLITS,
    EmbeddingSet,
    embedding_dir,
    load_embedding_set,
    save_embedding_set,
)
from arxiv_mrl.data.dataset import PaperBatch
from arxiv_mrl.data.fingerprint import fingerprint
from arxiv_mrl.data.preprocessing import _load_preprocessing_config
from arxiv_mrl.data.taxonomy import Taxonomy
from arxiv_mrl.evaluation.corpus import collect_labels
from arxiv_mrl.models.adapter import AdapterClassifier, EmbeddingAdapter, TiedPrototypeHeads
from arxiv_mrl.models.classification_heads import ClassificationHeads
from arxiv_mrl.training.datamodule import (
    CachedTensorDataset,
    class_weight_tensors,
    resolve_dataset_paths,
)
from arxiv_mrl.training.adapter_losses import hierarchical_contrastive, similarity_preservation
from arxiv_mrl.training.losses import ClassificationLoss
from arxiv_mrl.utils.config import ExperimentConfig, ProjectConfig, load_config

logger = logging.getLogger(__name__)

BASE_RUN_DEFAULT = "default"
ALL_LEVELS = ("group", "archive", "category")


@dataclass(frozen=True)
class AdapterSettings:
    """Adapter size and optimisation; every field can be overridden in the embedder's params."""

    seed: int = 0
    hidden_dim: int = 512
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 512
    max_epochs: int = 60
    patience: int = 8
    train_fraction: float = 1.0  # share of the train rows the adapter (and its class weights) sees
    base_run: str = BASE_RUN_DEFAULT
    # Hierarchical adapter components (all off = the plain adapter of the first study).
    tied_heads: bool = False  # taxonomy-tied cosine prototype heads shared across widths
    contrastive: float = 0.0  # weight of the hierarchical contrastive loss on every prefix
    preserve: float = 0.0  # weight of the neighbourhood-preservation loss on every prefix
    con_temperature: float = 0.1
    level_weights: tuple[float, float, float] = (0.25, 0.5, 1.0)  # group, archive, category


def _single_thread_torch() -> None:
    """The venv holds several OpenMP runtimes (torch, scikit-learn, xgboost's Homebrew libomp).

    A multi-threaded torch op segfaults on macOS once they coexist (see
    ``benchmark.runner._retrieval``). The adapters are tiny, so one thread costs little.
    """
    torch.set_num_threads(1)


def train_subset(n_rows: int, fraction: float, seed: int) -> Tensor:
    """Sorted indices of a seeded random ``fraction`` of ``n_rows`` train rows (all rows at 1.0)."""
    if not 0 < fraction <= 1:
        raise ValueError("train_fraction must be in (0, 1]")
    if fraction == 1:
        return torch.arange(n_rows)
    generator = torch.Generator().manual_seed(10_000 + seed)
    keep = max(1, round(fraction * n_rows))
    return torch.randperm(n_rows, generator=generator)[:keep].sort().values


def _subset_split(split: dict[str, Any], rows: Tensor) -> dict[str, Any]:
    """The train rows ``rows`` of a split's targets and masks."""
    return {
        key: {lv: tensor[rows] for lv, tensor in split[key].items()} for key in ("targets", "masks")
    }


def adapter_settings(params: dict[str, Any]) -> AdapterSettings:
    unknown = set(params) - {f.name for f in dataclasses.fields(AdapterSettings)}
    if unknown:
        raise ValueError(f"Unknown adapter params {sorted(unknown)}")
    if "level_weights" in params:
        params = {**params, "level_weights": tuple(params["level_weights"])}
    return AdapterSettings(**params)


def adapter_experiment(experiment: ExperimentConfig, out_dim: int) -> ExperimentConfig:
    """The experiment re-targeted at an adapter of width ``out_dim``.

    Matryoshka experiments keep their prefix widths below ``out_dim`` and add ``out_dim`` as the
    full width; fixed experiments supervise only the full width. Every width gets weight 1.0, as
    in the encoder experiments.
    """
    if experiment.representation == "matryoshka":
        dims = tuple(d for d in experiment.active_dimensions if d < out_dim) + (out_dim,)
    else:
        dims = (out_dim,)
    return dataclasses.replace(
        experiment, active_dimensions=dims, dimension_weights={d: 1.0 for d in dims}
    )


def load_targets(root: Path, project: ProjectConfig, run_dir: Path) -> dict[str, dict[str, Any]]:
    """group/archive/category targets and masks per split, in tensor-cache (= embedding) order."""
    cache = run_dir / "adapter_targets.pt"
    if cache.is_file():
        loaded: dict[str, dict[str, Any]] = torch.load(cache, weights_only=True)
        return loaded
    paths = resolve_dataset_paths(project, root)
    out: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        labels = collect_labels(CachedTensorDataset(paths.tensors(split)))
        out[split] = {"targets": labels.targets, "masks": labels.masks}
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache)
    return out


def _batch(split: dict[str, Any], levels: tuple[str, ...], index: Tensor | None) -> PaperBatch:
    """Targets and masks (the only fields the loss reads) of the rows in ``index``, or all rows."""
    pick = (lambda t: t) if index is None else (lambda t: t[index])
    return cast(
        PaperBatch,
        {
            "targets": {lv: pick(split["targets"][lv]) for lv in levels},
            "target_mask": {lv: pick(split["masks"][lv]) for lv in levels},
        },
    )


def train_adapter(
    base: EmbeddingSet,
    targets: dict[str, dict[str, Any]],
    experiment: ExperimentConfig,
    taxonomy: Taxonomy,
    label_maps: dict[str, dict[str, int]],
    class_weights: dict[str, Tensor],
    settings: AdapterSettings,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit one adapter; returns the adapted embeddings per split and a small training report."""
    _single_thread_torch()
    torch.manual_seed(settings.seed)
    x = {
        s: torch.from_numpy(np.array(getattr(base, s), dtype=np.float32))
        for s in SPLITS
    }
    exp = adapter_experiment(experiment, base.dim)
    adapter = EmbeddingAdapter(base.dim, base.dim, settings.hidden_dim, settings.dropout)
    rows = train_subset(x["train"].size(0), settings.train_fraction, settings.seed)
    fit_x = x["train"][rows]
    fit_targets = _subset_split(targets["train"], rows)
    adapter.init_from_pca(fit_x.numpy())
    class_counts = {lv: len(label_maps[lv]) for lv in exp.head_levels}
    heads: torch.nn.Module = (
        TiedPrototypeHeads(exp.active_dimensions, taxonomy, label_maps, exp.head_levels)
        if settings.tied_heads
        else ClassificationHeads(exp.active_dimensions, class_counts)
    )
    model = AdapterClassifier(adapter, heads, exp.active_dimensions)  # type: ignore[arg-type]
    level_w = dict(zip(("group", "archive", "category"), settings.level_weights, strict=True))
    extras = settings.contrastive > 0 or settings.preserve > 0
    loss_fn = ClassificationLoss(exp, taxonomy, label_maps=label_maps, class_weights=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay
    )
    generator = torch.Generator().manual_seed(settings.seed)
    n_train = fit_x.size(0)

    best_loss, best_state, best_epoch, stale = float("inf"), None, -1, 0
    for epoch in range(settings.max_epochs):
        model.train()
        order = torch.randperm(n_train, generator=generator)
        for start in range(0, n_train, settings.batch_size):
            index = order[start : start + settings.batch_size]
            batch = _batch(fit_targets, ALL_LEVELS, index)
            z = model.adapter(fit_x[index])
            loss = loss_fn(model.logits_from(z), batch)
            if extras:
                base_n = torch.nn.functional.normalize(fit_x[index], dim=-1)
                for d in exp.active_dimensions:
                    zd = torch.nn.functional.normalize(z[:, :d], dim=-1)
                    if settings.contrastive > 0:
                        loss = loss + settings.contrastive * hierarchical_contrastive(
                            zd, batch["targets"], batch["target_mask"], level_w,
                            settings.con_temperature,
                        ) / len(exp.active_dimensions)
                    if settings.preserve > 0:
                        loss = loss + settings.preserve * similarity_preservation(
                            zd, base_n
                        ) / len(exp.active_dimensions)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_batch = _batch(targets["val"], ALL_LEVELS, None)
            val_loss = float(loss_fn(model(x["val"]), val_batch))
        if val_loss < best_loss - 1e-5:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= settings.patience:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        embedded = {s: model.adapter(x[s]).numpy().astype(np.float32) for s in SPLITS}
    report = {
        "best_epoch": best_epoch,
        "epochs_run": epoch + 1,
        "best_val_loss": best_loss,
        "dimensions": list(exp.active_dimensions),
    }
    return embedded, report


def fit_adapter_spec(root: Path, spec: EmbedderSpec, run_dir: Path, *, force: bool = False) -> bool:
    """Train one ``adapter:<base>:<experiment>`` embedder unless its stored embeddings are current.

    The base embedding is read from the ``base_run`` benchmark run (default ``default``, a sibling
    of ``run_dir``) and copied into ``run_dir``. Returns whether an adapter was trained.
    """
    _single_thread_torch()
    settings = adapter_settings(spec.params)
    base_dir = run_dir.parent / settings.base_run
    base_label = spec.adapter_base
    _stage_base(base_dir, run_dir, base_label)
    base = load_embedding_set(run_dir, base_label)
    if base is None:
        raise FileNotFoundError(
            f"Base embeddings {base_label!r} not found under {base_dir}; "
            f"compute them first (make bench-embed FAMILY=baselines)"
        )
    project = load_config(root, spec.adapter_experiment)
    experiment = project.experiment
    fp = fingerprint(
        [embedding_dir(run_dir, base_label) / "meta.json"],
        {"spec": dataclasses.asdict(spec), "dims": experiment.active_dimensions},
    )
    if not force and load_embedding_set(run_dir, spec.label, expected_fp=fp) is not None:
        logger.info("[%s] adapter embeddings up to date (%s)", spec.label, fp)
        return False
    paths = resolve_dataset_paths(project, root)
    label_maps = json.loads(paths.label_maps.read_text(encoding="utf-8"))
    taxonomy = Taxonomy.from_json(paths.taxonomy)
    targets = load_targets(root, project, run_dir)
    imbalance = _load_preprocessing_config(root).get("imbalance", {})
    n_rows = int(targets["train"]["targets"][experiment.head_levels[0]].size(0))
    train = _subset_split(
        targets["train"], train_subset(n_rows, settings.train_fraction, settings.seed)
    )
    counts = {
        lv: Counter(train["targets"][lv][train["masks"][lv]].tolist())
        for lv in experiment.head_levels
    }
    weights = class_weight_tensors(
        counts,
        label_maps,
        method=imbalance.get("class_weight", "effective_number"),
        beta=float(imbalance.get("effective_number_beta", 0.999)),
    )
    start = time.perf_counter()
    embedded, report = train_adapter(
        base, targets, experiment, taxonomy, label_maps, weights, settings
    )
    seconds = time.perf_counter() - start
    es = EmbeddingSet(
        spec.label,
        embedded["train"],
        embedded["val"],
        embedded["test"],
        nested=experiment.representation == "matryoshka",
        family="adapter",
    )
    save_embedding_set(
        run_dir,
        es,
        fp,
        {"name": spec.name, "base": base_label, "train_seconds": seconds, **report},
    )
    logger.info("[%s] trained in %.0fs: %s", spec.label, seconds, report)
    return True


def run_adapters(
    root: Path, cfg: BenchmarkConfig, *, force: bool = False, only: list[str] | None = None
) -> list[str]:
    """Train every adapter embedder of ``cfg`` whose stored embeddings are missing or stale."""
    specs = [s for s in cfg.embedders if s.is_adapter and (not only or s.label in only)]
    if not specs:
        raise ValueError("The benchmark config lists no adapter:<base>:<experiment> embedders")
    run_dir = cfg.run_dir(root)
    return [s.label for s in specs if fit_adapter_spec(root, s, run_dir, force=force)]


def _stage_base(base_dir: Path, run_dir: Path, label: str) -> None:
    """Copy a base embedding (and the benchmark's label cache) into the adapter run once."""
    target = embedding_dir(run_dir, label)
    source = embedding_dir(base_dir, label)
    if not target.exists() and source.exists():
        shutil.copytree(source, target)
    for name in ("labels.npz", "labels.json"):
        if (base_dir / name).is_file() and not (run_dir / name).exists():
            run_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(base_dir / name, run_dir / name)

