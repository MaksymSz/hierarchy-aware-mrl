"""Evaluation plots written next to metrics.json; one failing plot never aborts an evaluation."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.patches
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torchmetrics.classification import MulticlassF1Score

from arxiv_mrl.evaluation.corpus import SplitLabels
from arxiv_mrl.evaluation.extraction import Extraction
from arxiv_mrl.evaluation.metrics import confusion_matrix
from arxiv_mrl.evaluation.scoring import ScoringContext

logger = logging.getLogger(__name__)

DPI = 150
_MIN_UMAP_POINTS = 10


@dataclass(frozen=True)
class _PlotInputs:
    results: dict[str, Any]
    extraction: Extraction
    predictions: dict[int, dict[str, Tensor]]
    train: SplitLabels
    test: SplitLabels
    ctx: ScoringContext

    @property
    def width(self) -> int:
        """Widest scored width: the one the per-class plots describe."""
        return max(self.predictions)


def _short(name: str) -> str:
    return name.removeprefix("g:").removeprefix("a:")


def _number(entry: dict[str, Any], *keys: str) -> float | None:
    node: Any = entry
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return float(node) if isinstance(node, (int, float)) else None


def _category_group_ids(ctx: ScoringContext) -> Tensor:
    """[num_categories] group id per category, resolved through the taxonomy."""
    group_ids = {name: i for i, name in ctx.id_to_label["group"].items()}
    lut = torch.empty(ctx.num_categories, dtype=torch.long)
    for category_id, name in ctx.id_to_label["category"].items():
        lut[category_id] = group_ids[ctx.taxonomy.path(name)[0]]
    return lut


def _level_predictions(inp: _PlotInputs, level: str) -> Tensor:
    """Predictions at the widest width; group falls back to the group of the predicted category."""
    preds = inp.predictions[inp.width]
    if level in preds:
        return preds[level]
    if level == "group" and "category" in preds:
        return _category_group_ids(inp.ctx)[preds["category"]]
    raise KeyError(f"no {level!r} predictions at width {inp.width}")


def _metrics_vs_width(inp: _PlotInputs, path: Path) -> None:
    widths = inp.results["widths"]
    dims = sorted(int(d) for d in widths)
    entries = [widths[str(d)] for d in dims]
    retrieval_keys = sorted(
        {
            key
            for e in entries
            for key in e.get("retrieval", {})
            if key.startswith(("precision@", "mrr@"))
        }
    )
    panels: dict[str, dict[str, tuple[str, ...]]] = {  # series label -> key path in a width entry
        "Classification": {
            "accuracy": ("accuracy",),
            "top-3 accuracy": ("top3_accuracy",),
            "macro F1": ("macro_f1",),
        },
        "Hierarchy": {
            "group accuracy": ("group_accuracy",),
            "hierarchical consistency": ("hierarchical_consistency",),
        },
        "Retrieval (test vs train)": {key: ("retrieval", key) for key in retrieval_keys},
        "Clustering NMI": {
            level: ("clustering", level, "nmi") for level in ("group", "archive", "category")
        },
    }
    figure = Figure(figsize=(11, 8))
    for ax, (title, series) in zip(figure.subplots(2, 2).flat, panels.items(), strict=True):
        drawn = False
        for label, key_path in series.items():
            points = [(d, _number(e, *key_path)) for d, e in zip(dims, entries, strict=True)]
            points = [(d, v) for d, v in points if v is not None]
            if points:
                ax.plot(*zip(*points, strict=True), marker="o", label=label)
                drawn = True
        ax.set_title(title)
        ax.set_xscale("log", base=2)
        ax.set_xticks(dims, [str(d) for d in dims])
        ax.minorticks_off()
        ax.set_xlabel("embedding width d")
        ax.grid(alpha=0.3)
        if drawn:
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "not available", ha="center", va="center", transform=ax.transAxes)
    figure.suptitle(f"{inp.results['model']}: test metrics vs embedding width")
    figure.tight_layout()
    figure.savefig(path, dpi=DPI)


def _confusion(inp: _PlotInputs, level: str, path: Path) -> None:
    valid = inp.test.masks[level]
    target = inp.test.targets[level][valid]
    pred = _level_predictions(inp, level)[valid]
    names = inp.ctx.id_to_label[level]
    count = len(names)
    matrix = confusion_matrix(pred, target, num_classes=count, normalize="true").nan_to_num(0.0)

    order = list(range(count))
    groups = [""] * count
    if level == "category":  # order by taxonomy path so errors within a group sit on the diagonal
        paths = {i: inp.ctx.taxonomy.path(names[i]) for i in order}
        order.sort(key=lambda i: paths[i])
        groups = [paths[i][0] for i in order]
    matrix = matrix[order][:, order]

    figure = Figure(figsize=(8, 7) if level == "group" else (11, 10))
    ax = figure.subplots()
    image = ax.imshow(matrix.numpy(), cmap="Blues", vmin=0.0, vmax=1.0)
    figure.colorbar(image, ax=ax, label="share of true class")
    if level == "group":
        labels = [_short(names[i]) for i in order]
        ax.set_xticks(range(count), labels, rotation=90)
        ax.set_yticks(range(count), labels)
    else:
        starts = [i for i in range(count) if i == 0 or groups[i] != groups[i - 1]]
        ends = [*starts[1:], count]
        centers = [(s + e - 1) / 2 for s, e in zip(starts, ends, strict=True)]
        labels = [_short(groups[s]) for s in starts]
        ax.set_xticks(centers, labels, rotation=90)
        ax.set_yticks(centers, labels)
        for boundary in starts[1:]:
            ax.axhline(boundary - 0.5, color="grey", linewidth=0.6)
            ax.axvline(boundary - 0.5, color="grey", linewidth=0.6)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{inp.results['model']}: {level} confusion at d={inp.width} (row-normalized)")
    figure.tight_layout()
    figure.savefig(path, dpi=DPI)


def _category_scores(inp: _PlotInputs) -> tuple[Tensor, Tensor, Tensor]:
    """(F1, test support, train support) per category at the widest width."""
    valid = inp.test.masks["category"]
    target = inp.test.targets["category"][valid]
    pred = inp.predictions[inp.width]["category"][valid]
    count = inp.ctx.num_categories
    f1 = MulticlassF1Score(count, average=None)(pred, target)
    test_support = torch.bincount(target, minlength=count)
    train_valid = inp.train.masks["category"]
    train_support = torch.bincount(inp.train.targets["category"][train_valid], minlength=count)
    return f1, test_support, train_support


def per_category_f1_table(
    results: dict[str, Any],
    extraction: Extraction,
    predictions: dict[int, dict[str, Tensor]],
    train: SplitLabels,
    test: SplitLabels,
    ctx: ScoringContext,
) -> dict[str, list[Any]]:
    """Per-category F1 and support at the widest width, as columns; weakest categories first."""
    if not predictions:
        return {}
    inp = _PlotInputs(results, extraction, predictions, train, test, ctx)
    f1, test_support, train_support = _category_scores(inp)
    group_of = _category_group_ids(ctx)
    rows = sorted(
        (i for i in range(ctx.num_categories) if int(test_support[i]) > 0),
        key=lambda i: float(f1[i]),
    )
    return {
        "category": [ctx.id_to_label["category"][i] for i in rows],
        "group": [_short(ctx.id_to_label["group"][int(group_of[i])]) for i in rows],
        "f1": [float(f1[i]) for i in rows],
        "test_support": [int(test_support[i]) for i in rows],
        "train_support": [int(train_support[i]) for i in rows],
        "width": [inp.width] * len(rows),
    }


def _per_class_f1(inp: _PlotInputs, path: Path) -> None:
    f1, test_support, train_support = _category_scores(inp)
    count = inp.ctx.num_categories
    classes = sorted(
        (i for i in range(count) if int(test_support[i]) > 0),
        key=lambda i: -int(train_support[i]),
    )
    group_of = _category_group_ids(inp.ctx)
    colors = matplotlib.colormaps["tab10"]

    figure = Figure(figsize=(12, 5))
    ax = figure.subplots()
    ax.bar(
        range(len(classes)),
        [float(f1[i]) for i in classes],
        color=[colors(int(group_of[i]) % 10) for i in classes],
    )
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(-0.5, len(classes) - 0.5)
    ax.set_xlabel("categories, most to least train support")
    ax.set_ylabel("F1")
    ax.set_xticks([])
    support_ax = ax.twinx()
    support_ax.plot(
        range(len(classes)),
        [max(int(train_support[i]), 1) for i in classes],
        color="black",
        linewidth=1.2,
    )
    support_ax.set_yscale("log")
    support_ax.set_ylabel("train papers (black line)")
    handles = [
        matplotlib.patches.Patch(color=colors(i % 10), label=_short(name))
        for i, name in sorted(inp.ctx.id_to_label["group"].items())
    ]
    ax.legend(handles=handles, fontsize=7, ncols=2, loc="upper right")
    macro = float(f1[classes].mean())
    ax.set_title(f"{inp.results['model']}: per-category F1 at d={inp.width} (macro {macro:.3f})")
    figure.tight_layout()
    figure.savefig(path, dpi=DPI)


def _umap_2d(embeddings: Tensor, seed: int) -> Any:
    import umap

    reducer = umap.UMAP(n_components=2, n_neighbors=min(15, len(embeddings) - 1), random_state=seed)
    return reducer.fit_transform(embeddings.numpy())


def _embedding_umap(inp: _PlotInputs, path: Path) -> None:
    valid = inp.test.masks["group"]
    if int(valid.sum()) < _MIN_UMAP_POINTS:
        raise ValueError(f"need at least {_MIN_UMAP_POINTS} labeled test papers for UMAP")
    coords = _umap_2d(inp.extraction.test[valid], inp.ctx.seed)
    labels = inp.test.targets["group"][valid]
    colors = matplotlib.colormaps["tab10"]

    figure = Figure(figsize=(8, 7))
    ax = figure.subplots()
    for group_id, name in sorted(inp.ctx.id_to_label["group"].items()):
        selected = (labels == group_id).numpy()
        if selected.any():
            ax.scatter(
                coords[selected, 0],
                coords[selected, 1],
                s=6,
                color=colors(group_id % 10),
                label=_short(name),
            )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(markerscale=2, fontsize=8)
    ax.set_title(f"{inp.results['model']}: UMAP of full-width test embeddings by group")
    figure.tight_layout()
    figure.savefig(path, dpi=DPI)


def write_plots(
    results: dict[str, Any],
    extraction: Extraction,
    predictions: dict[int, dict[str, Tensor]],
    train: SplitLabels,
    test: SplitLabels,
    ctx: ScoringContext,
    out_dir: Path,
) -> list[Path]:
    """Write every evaluation plot into ``out_dir`` and return the files that were produced.

    ``predictions`` is the per-width, per-level output captured from ``score_widths``. A plot
    that fails is logged and skipped so the metrics already on disk stay usable.
    """
    if not predictions:
        logger.warning("No scored widths; skipping plots")
        return []
    inp = _PlotInputs(results, extraction, predictions, train, test, ctx)
    plots: dict[str, Callable[[Path], None]] = {
        "metrics_vs_width.png": lambda p: _metrics_vs_width(inp, p),
        "confusion_group.png": lambda p: _confusion(inp, "group", p),
        "confusion_category.png": lambda p: _confusion(inp, "category", p),
        "per_class_f1.png": lambda p: _per_class_f1(inp, p),
        "embedding_umap.png": lambda p: _embedding_umap(inp, p),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, draw in plots.items():
        target = out_dir / name
        try:
            draw(target)
        except Exception:
            logger.warning("Skipping plot %s", name, exc_info=True)
            continue
        written.append(target)
    logger.info("Wrote %d/%d plots to %s", len(written), len(plots), out_dir)
    return written
