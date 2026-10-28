"""Grid planning: expand embedders x reductions x widths x classifiers x seeds into cells."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from arxiv_mrl.benchmark.config import BenchmarkConfig


@dataclass(frozen=True)
class Cell:
    """One benchmark measurement. ``embedder``/``classifier`` are config labels."""

    embedder: str
    reduction: str
    dim: int
    classifier: str
    seed: int

    @property
    def cell_id(self) -> str:
        return f"{self.embedder}__{self.reduction}__d{self.dim}__{self.classifier}__s{self.seed}"

    @property
    def group(self) -> tuple[str, str]:
        """Cells of one group share a loaded/reduced embedding."""
        return (self.embedder, self.reduction)


def read_native_dims(run_dir: Path, config: BenchmarkConfig) -> dict[str, int]:
    """Native width per embedder label: from stored embeddings when present, else the default."""
    dims: dict[str, int] = {}
    for spec in config.embedders:
        meta = run_dir / "embeddings" / spec.label / "meta.json"
        if meta.is_file():
            dims[spec.label] = int(json.loads(meta.read_text(encoding="utf-8"))["dim"])
        else:
            dims[spec.label] = spec.default_dim()
    return dims


def read_native_nested(run_dir: Path, config: BenchmarkConfig) -> dict[str, bool | None]:
    """Whether stored embeddings report themselves as nested (checkpoints), else None."""
    nested: dict[str, bool | None] = {}
    for spec in config.embedders:
        meta = run_dir / "embeddings" / spec.label / "meta.json"
        nested[spec.label] = (
            json.loads(meta.read_text(encoding="utf-8")).get("nested") if meta.is_file() else None
        )
    return nested


def plan_cells(
    config: BenchmarkConfig,
    native_dims: Mapping[str, int] | None = None,
    native_nested: Mapping[str, bool | None] | None = None,
) -> tuple[list[Cell], list[dict[str, Any]]]:
    """Return ``(cells, skipped)``; skipped entries carry the reason a combination is invalid.

    Nested embedders (SVD/LSA, Matryoshka models) are only reduced by ``prefix``: their leading
    coordinates are the trained/ordered ones. Everything else runs every configured reduction,
    so "naive truncation vs. PCA vs. learned nesting" is an explicit comparison.
    """
    cells: list[Cell] = []
    skipped: list[dict[str, Any]] = []
    for spec in config.embedders:
        native = (native_dims or {}).get(spec.label, spec.default_dim())
        nested = spec.is_nested((native_nested or {}).get(spec.label))
        reductions = ("prefix",) if nested else config.reductions
        for reduction in reductions:
            for dim in config.dimensions:
                if dim > native:
                    skipped.append(
                        {
                            "embedder": spec.label,
                            "reduction": reduction,
                            "dim": dim,
                            "reason": f"width {dim} exceeds native width {native}",
                        }
                    )
                    continue
                for clf in config.classifiers:
                    for seed in config.seeds:
                        cells.append(Cell(spec.label, reduction, dim, clf.label, seed))
    return cells, skipped


def select_shard(cells: Iterable[Cell], index: int, count: int) -> list[Cell]:
    """Deterministic shard by (embedder, reduction) group so each shard loads each embedding once."""
    if count < 1 or not 0 <= index < count:
        raise ValueError(f"invalid shard {index}/{count}")
    cells = list(cells)
    groups = sorted({c.group for c in cells})
    mine = {g for i, g in enumerate(groups) if i % count == index}
    return [c for c in cells if c.group in mine]


def parse_shard(text: str) -> tuple[int, int]:
    """``"i/n"`` -> ``(i, n)`` with ``0 <= i < n``."""
    try:
        left, right = text.split("/")
        index, count = int(left), int(right)
    except ValueError:
        raise ValueError(f"--shard must look like 0/4, got {text!r}") from None
    select_shard([], index, count)  # validates the range
    return index, count


def write_plan(
    path: Path, cells: list[Cell], skipped: list[dict[str, Any]], config: BenchmarkConfig
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_name": config.run_name,
        "num_cells": len(cells),
        "num_skipped": len(skipped),
        "cells": [{"cell_id": c.cell_id, **asdict(c)} for c in cells],
        "skipped": skipped,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
