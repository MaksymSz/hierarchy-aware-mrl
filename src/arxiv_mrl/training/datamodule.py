"""Lightning data module over the on-disk tensor cache written by `preprocess --step tensors`."""

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from arxiv_mrl.data.class_weights import balanced_weights, effective_number_weights
from arxiv_mrl.data.dataset import PaperBatch, PaperExample, collate_fn, load_vocabulary
from arxiv_mrl.data.preprocessing import _load_preprocessing_config
from arxiv_mrl.data.taxonomy import Taxonomy
from arxiv_mrl.utils.config import ProjectConfig
from arxiv_mrl.utils.reproducibility import seed_worker

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class DatasetPaths:
    processed: Path
    vocabulary: Path
    label_maps: Path
    taxonomy: Path
    manifest: Path

    def tensors(self, split: str) -> Path:
        return self.processed / "tensors" / split


def resolve_dataset_paths(config: ProjectConfig, root: Path) -> DatasetPaths:
    processed = root / config.data.processed_dir
    return DatasetPaths(
        processed=processed,
        vocabulary=processed / "vocabulary.txt",
        label_maps=processed / "label_maps.json",
        taxonomy=root / config.data.taxonomy_file,
        manifest=processed / "manifest.jsonl",
    )


def validate_dataset_paths(paths: DatasetPaths) -> None:
    """Fail before any run directory exists when a training input is missing."""
    required = [paths.vocabulary, paths.label_maps, paths.taxonomy, paths.manifest]
    required += [paths.tensors(split) for split in ("train", "val")]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing training inputs (run `make preprocess` first): " + ", ".join(missing)
        )
    if not any(paths.tensors("train").glob("*.pt")):
        raise FileNotFoundError(f"No cached training tensors in {paths.tensors('train')}")


class CachedTensorDataset(Dataset[PaperExample]):
    """Lazily reads `<split>/<idx>.pt` files; indices must be contiguous from 0."""

    def __init__(self, directory: Path) -> None:
        matches = (re.fullmatch(r"(\d+)\.pt", f.name) for f in directory.glob("*.pt"))
        indices = sorted(int(m.group(1)) for m in matches if m)
        if indices != list(range(len(indices))):
            raise ValueError(f"Tensor cache {directory} has gaps; re-run preprocess --step tensors")
        self.directory = directory
        self._length = len(indices)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> PaperExample:
        if not 0 <= index < self._length:
            raise IndexError(f"Index {index} out of range for dataset of size {self._length}")
        loaded: Any = torch.load(self.directory / f"{index}.pt", weights_only=True)
        return PaperExample(
            token_ids=loaded["token_ids"],
            attention_mask=loaded["attention_mask"],
            targets=loaded["targets"],
            target_mask=loaded["target_mask"],
            pos_bow=loaded["pos_bow"],
        )


def level_class_counts(
    dataset: Dataset[PaperExample], label_maps: dict[str, dict[str, int]], levels: tuple[str, ...]
) -> dict[str, Counter[int]]:
    """Count labeled training examples per class index at each level."""
    counts: dict[str, Counter[int]] = {level: Counter() for level in levels}
    for i in range(len(dataset)):  # type: ignore[arg-type]
        example = dataset[i]
        for level in levels:
            if bool(example["target_mask"][level]):
                counts[level][int(example["targets"][level])] += 1
    return counts


def class_weight_tensors(
    counts: dict[str, Counter[int]],
    label_maps: dict[str, dict[str, int]],
    *,
    method: str,
    beta: float,
) -> dict[str, Tensor]:
    """Per-level weight vectors indexed by label ID, derived from training-target counts."""
    if method not in ("none", "balanced", "effective_number"):
        raise ValueError(f"Unknown class_weight method: {method!r}")
    tensors: dict[str, Tensor] = {}
    for level, counter in counts.items():
        size = len(label_maps[level])
        named = {str(i): counter.get(i, 0) for i in range(size)}
        if method == "none":
            weights = {k: 1.0 for k in named}
        elif method == "balanced":
            weights = balanced_weights({k: v for k, v in named.items() if v > 0})
        else:
            weights = effective_number_weights({k: v for k, v in named.items() if v > 0}, beta)
        fallback = sum(weights.values()) / len(weights) if weights else 1.0
        tensors[level] = torch.tensor([weights.get(str(i), fallback) for i in range(size)])
    return tensors


class ArxivDataModule(pl.LightningDataModule):
    def __init__(self, config: ProjectConfig, root: Path) -> None:
        super().__init__()
        self.config = config
        self.root = root
        self.paths = resolve_dataset_paths(config, root)
        self.datasets: dict[str, CachedTensorDataset] = {}
        self.vocabulary: dict[str, int] = {}
        self.label_maps: dict[str, dict[str, int]] = {}
        self.taxonomy: Taxonomy | None = None
        self.class_weights: dict[str, Tensor] = {}

    def setup(self, stage: str | None = None) -> None:
        if self.datasets:
            return
        validate_dataset_paths(self.paths)
        self.vocabulary = load_vocabulary(self.paths.vocabulary)
        self.label_maps = json.loads(self.paths.label_maps.read_text(encoding="utf-8"))
        self.taxonomy = Taxonomy.from_json(self.paths.taxonomy).with_synthetic_other()
        levels = self.config.experiment.head_levels
        for level in levels:
            if not self.label_maps.get(level):
                raise ValueError(f"label_maps.json has no classes for level {level!r}")
        for split in SPLITS:
            directory = self.paths.tensors(split)
            if directory.exists():
                self.datasets[split] = CachedTensorDataset(directory)
        if len(self.datasets["train"]) == 0 or len(self.datasets.get("val", [])) == 0:
            raise ValueError("Train and validation tensor caches must be non-empty")

        imbalance = _load_preprocessing_config(self.root).get("imbalance", {})
        counts = level_class_counts(self.datasets["train"], self.label_maps, levels)
        self.class_weights = class_weight_tensors(
            counts,
            self.label_maps,
            method=imbalance.get("class_weight", "effective_number"),
            beta=float(imbalance.get("effective_number_beta", 0.999)),
        )
        logger.info(
            "Data ready: %s examples, vocab=%d, classes=%s",
            {s: len(d) for s, d in self.datasets.items()},
            len(self.vocabulary),
            {level: len(self.label_maps[level]) for level in levels},
        )

    @property
    def class_counts(self) -> dict[str, int]:
        return {level: len(self.label_maps[level]) for level in self.config.experiment.head_levels}

    def _loader(self, split: str, *, shuffle: bool) -> DataLoader[PaperBatch]:
        train_cfg = self.config.training
        generator = torch.Generator().manual_seed(train_cfg.seed)
        return DataLoader(
            self.datasets[split],
            batch_size=train_cfg.batch_size,
            shuffle=shuffle,
            num_workers=train_cfg.num_workers,
            collate_fn=collate_fn,
            worker_init_fn=seed_worker if train_cfg.num_workers else None,
            generator=generator,
            persistent_workers=train_cfg.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader[PaperBatch]:
        return self._loader("train", shuffle=True)

    def val_dataloader(self) -> DataLoader[PaperBatch]:
        return self._loader("val", shuffle=False)

    def test_dataloader(self) -> DataLoader[PaperBatch]:
        if "test" not in self.datasets:
            raise FileNotFoundError(f"No test tensors in {self.paths.tensors('test')}")
        return self._loader("test", shuffle=False)
