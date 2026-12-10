"""Label arrays for the benchmark, read once from the tensor cache and cached as ``labels.npz``."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from arxiv_mrl.data.fingerprint import fingerprint

if TYPE_CHECKING:
    from arxiv_mrl.utils.config import ProjectConfig

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
LEVELS = ("group", "archive", "category")


@dataclass(frozen=True)
class SplitTargets:
    """Category and group targets for one split, row-aligned with that split's embeddings.

    ``*_mask`` is False where the level is absent (e.g. a category dropped by the rare-class
    policy); such rows are neither trained on nor scored.
    """

    category: NDArray[np.int64]
    category_mask: NDArray[np.bool_]
    group: NDArray[np.int64]
    group_mask: NDArray[np.bool_]

    def __len__(self) -> int:
        return int(self.category.shape[0])


@dataclass(frozen=True)
class BenchmarkData:
    train: SplitTargets
    val: SplitTargets
    test: SplitTargets
    category_to_group: NDArray[np.int64]
    category_names: tuple[str, ...]
    fingerprint: str = ""

    @property
    def num_categories(self) -> int:
        return len(self.category_names)

    def split(self, name: str) -> SplitTargets:
        return {"train": self.train, "val": self.val, "test": self.test}[name]


def _save(path: Path, data: BenchmarkData) -> None:
    arrays: dict[str, Any] = {"category_to_group": data.category_to_group}
    for name in SPLITS:
        t = data.split(name)
        arrays[f"{name}_category"] = t.category
        arrays[f"{name}_category_mask"] = t.category_mask
        arrays[f"{name}_group"] = t.group
        arrays[f"{name}_group_mask"] = t.group_mask
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    path.with_suffix(".json").write_text(
        json.dumps({"fingerprint": data.fingerprint, "category_names": data.category_names}),
        encoding="utf-8",
    )


def _load(path: Path) -> BenchmarkData | None:
    meta_path = path.with_suffix(".json")
    if not path.is_file() or not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(path) as z:
        splits = {
            name: SplitTargets(
                z[f"{name}_category"].astype(np.int64),
                z[f"{name}_category_mask"].astype(bool),
                z[f"{name}_group"].astype(np.int64),
                z[f"{name}_group_mask"].astype(bool),
            )
            for name in SPLITS
        }
        mapping = z["category_to_group"].astype(np.int64)
    return BenchmarkData(
        splits["train"],
        splits["val"],
        splits["test"],
        mapping,
        tuple(meta["category_names"]),
        meta["fingerprint"],
    )


def save_cached_targets(run_dir: Path, data: BenchmarkData) -> None:
    """Persist ``BenchmarkData`` under ``<run_dir>/labels.npz``."""
    _save(run_dir / "labels.npz", data)


def load_cached_targets(run_dir: Path) -> BenchmarkData | None:
    """Load cached ``BenchmarkData`` from ``<run_dir>/labels.npz`` without fingerprint checks."""
    return _load(run_dir / "labels.npz")


def data_fingerprint(config: ProjectConfig, root: Path) -> str:
    processed = root / config.data.processed_dir
    return fingerprint([processed / "manifest.pkl", processed / "label_maps.json"], None)


def load_benchmark_data(config: ProjectConfig, root: Path, run_dir: Path) -> BenchmarkData:
    """Targets for train/val/test in tensor-cache order (same rows the embeddings are in).

    The first call reads every cached ``.pt`` file; the result is stored in
    ``<run_dir>/labels.npz`` and reused until the processed manifest or label maps change.
    """
    fp = data_fingerprint(config, root)
    cache = run_dir / "labels.npz"
    cached = _load(cache)
    if cached is not None and cached.fingerprint == fp:
        return cached

    # Heavy imports stay here so planning/aggregation never need torch.
    from arxiv_mrl.data.taxonomy import Taxonomy
    from arxiv_mrl.evaluation.corpus import collect_labels
    from arxiv_mrl.evaluation.metrics import category_to_group_ids
    from arxiv_mrl.training.datamodule import CachedTensorDataset, resolve_dataset_paths

    paths = resolve_dataset_paths(config, root)
    for needed in (paths.label_maps, paths.taxonomy):
        if not needed.is_file():
            raise FileNotFoundError(f"Missing {needed}; run `make preprocess` first")
    label_maps = json.loads(paths.label_maps.read_text(encoding="utf-8"))
    taxonomy = Taxonomy.from_json(paths.taxonomy).with_synthetic_other()

    splits: dict[str, SplitTargets] = {}
    for name in SPLITS:
        directory = paths.tensors(name)
        if not directory.is_dir():
            raise FileNotFoundError(f"No tensor cache for split {name!r}: {directory}")
        logger.info("Reading labels for split %s from %s", name, directory)
        labels = collect_labels(CachedTensorDataset(directory))
        splits[name] = SplitTargets(
            labels.targets["category"].numpy().astype(np.int64),
            labels.masks["category"].numpy().astype(bool),
            labels.targets["group"].numpy().astype(np.int64),
            labels.masks["group"].numpy().astype(bool),
        )
    names = [""] * len(label_maps["category"])
    for name, idx in label_maps["category"].items():
        names[idx] = name
    data = BenchmarkData(
        splits["train"],
        splits["val"],
        splits["test"],
        category_to_group_ids(label_maps, taxonomy).numpy().astype(np.int64),
        tuple(names),
        fp,
    )
    _save(cache, data)
    return data
