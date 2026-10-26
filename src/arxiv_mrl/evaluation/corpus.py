"""Raw text per split (for text embedders) and labels aligned with the tensor cache."""

from dataclasses import dataclass
from datetime import date

import pandas as pd
import torch
from torch import Tensor

from arxiv_mrl.data.dataset import PaperRecord, compose_text
from arxiv_mrl.training.datamodule import CachedTensorDataset, DatasetPaths

LEVELS = ("group", "archive", "category")


@dataclass(frozen=True)
class SplitLabels:
    """Per-level targets [N] and validity masks [N] (False = level absent for that paper)."""

    targets: dict[str, Tensor]
    masks: dict[str, Tensor]


def _compose(title: str, abstract: str) -> str:
    record = PaperRecord("", title, abstract, date.min, "", ())
    return compose_text(record)


def load_split_texts(paths: DatasetPaths, split: str, *, expected: int) -> list[str]:
    """Title + abstract per paper, in the row order `build_tensor_cache` wrote the tensors."""
    manifest = paths.processed / "manifest.pkl"
    if not manifest.exists():
        raise FileNotFoundError(f"Processed manifest missing: {manifest}; run `make preprocess`")
    frame = pd.read_pickle(manifest)
    rows = frame[frame["split"] == split].reset_index(drop=True)
    if len(rows) != expected:
        raise ValueError(
            f"manifest.pkl has {len(rows)} {split!r} papers but the tensor cache has {expected}; "
            "out of sync, re-run preprocessing"
        )
    return [_compose(str(r.title), str(r.abstract)) for r in rows.itertuples()]


def collect_labels(dataset: CachedTensorDataset) -> SplitLabels:
    """Stack every cached example's targets and masks, in index order."""
    targets: dict[str, list[Tensor]] = {level: [] for level in LEVELS}
    masks: dict[str, list[Tensor]] = {level: [] for level in LEVELS}
    for i in range(len(dataset)):
        example = dataset[i]
        for level in LEVELS:
            targets[level].append(example["targets"][level])
            masks[level].append(example["target_mask"][level])
    return SplitLabels(
        {level: torch.stack(v) for level, v in targets.items()},
        {level: torch.stack(v).bool() for level, v in masks.items()},
    )
