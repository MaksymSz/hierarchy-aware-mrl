"""Per-width scoring shared by every model: trained heads where they exist, probes elsewhere."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from torch import Tensor

from arxiv_mrl.data.taxonomy import Taxonomy
from arxiv_mrl.evaluation.clustering import clustering_metrics
from arxiv_mrl.evaluation.corpus import SplitLabels
from arxiv_mrl.evaluation.extraction import TOP_K_CATEGORY, Extraction
from arxiv_mrl.evaluation.metrics import (
    classification_metrics,
    hierarchical_consistency,
    predicted_paths,
)
from arxiv_mrl.evaluation.probe import fit_predict_probe
from arxiv_mrl.evaluation.retrieval import retrieval_metrics

CLUSTER_LEVELS = ("group", "archive", "category")


@dataclass(frozen=True)
class ScoringContext:
    levels: tuple[str, ...]  # levels classified at probed widths; must include "category"
    dimensions: tuple[int, ...]  # widths to score; those above the embedding width are skipped
    id_to_label: Mapping[str, Mapping[int, str]]
    taxonomy: Taxonomy
    num_categories: int
    retrieval_k: tuple[int, ...]
    seed: int
    probe_c: float
    probe_max_iter: int


def _predictions(
    extraction: Extraction, train: SplitLabels, ctx: ScoringContext, dim: int
) -> tuple[dict[str, Tensor], Tensor, str]:
    """(per-level test predictions, category top-k ids, "head" | "probe") at one width."""
    if dim in extraction.head_preds:
        return extraction.head_preds[dim], extraction.head_topk[dim], "head"
    pred: dict[str, Tensor] = {}
    top: Tensor | None = None
    for level in ctx.levels:
        level_pred, level_top = fit_predict_probe(
            extraction.train[:, :dim],
            train.targets[level],
            train.masks[level],
            extraction.test[:, :dim],
            top_k=TOP_K_CATEGORY,
            c=ctx.probe_c,
            max_iter=ctx.probe_max_iter,
            seed=ctx.seed,
        )
        pred[level] = level_pred
        if level == "category":
            top = level_top
    assert top is not None
    return pred, top, "probe"


def score_widths(
    extraction: Extraction,
    train: SplitLabels,
    test: SplitLabels,
    ctx: ScoringContext,
    predictions_out: dict[int, dict[str, Tensor]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Classification, hierarchy, retrieval and clustering metrics at every available width.

    When ``predictions_out`` is given, each scored width's per-level test predictions are stored
    in it (width -> level -> predicted ids) so callers can reuse them without refitting probes.
    """
    valid = test.masks["category"]
    corpus_valid = train.masks["category"]
    widths: dict[str, dict[str, Any]] = {}
    for dim in ctx.dimensions:
        if dim > extraction.dim:
            continue
        pred, top, source = _predictions(extraction, train, ctx, dim)
        if predictions_out is not None:
            predictions_out[dim] = pred
        entry: dict[str, Any] = classification_metrics(
            pred["category"][valid], test.targets["category"][valid], num_classes=ctx.num_categories
        )
        hits = (top == test.targets["category"].unsqueeze(1)).any(dim=1)
        entry["top3_accuracy"] = float(hits[valid].float().mean())
        if "group" in pred:
            group_valid = test.masks["group"]
            if bool(group_valid.any()):
                group_hits = pred["group"] == test.targets["group"]
                entry["group_accuracy"] = float(group_hits[group_valid].float().mean())
        if all(level in pred for level in CLUSTER_LEVELS):
            paths = predicted_paths(
                pred["group"].tolist(),
                pred["archive"].tolist(),
                pred["category"].tolist(),
                ctx.id_to_label,
                ctx.taxonomy,
            )
            entry["hierarchical_consistency"] = hierarchical_consistency(paths, ctx.taxonomy)
        entry["retrieval"] = retrieval_metrics(
            extraction.test[valid][:, :dim],
            extraction.train[corpus_valid][:, :dim],
            test.targets["category"][valid],
            train.targets["category"][corpus_valid],
            ks=ctx.retrieval_k,
        )
        entry["clustering"] = {}
        for level in CLUSTER_LEVELS:
            level_valid = test.masks[level]
            labels = test.targets[level][level_valid]
            if len(set(labels.tolist())) < 2:
                continue  # nothing to cluster against at this level
            entry["clustering"][level] = clustering_metrics(
                extraction.test[level_valid][:, :dim], labels, seed=ctx.seed
            )
        entry["classifier"] = source
        entry["embedding_bytes_per_paper"] = dim * 4  # float32
        widths[str(dim)] = entry
    return widths
