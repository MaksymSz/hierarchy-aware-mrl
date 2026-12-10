"""Custom metrics for the research question, computed after the grid has run.

* **TWA** (taxonomy-weighted accuracy) = ``1 - mean(dist(y, y_hat)) / max_dist`` where ``dist`` is
  the tree distance between category nodes. Accuracy with partial credit for near misses.
* **CLA** (cross-list-aware accuracy): correct when the prediction is the primary *or any
  cross-listed* category. ``ambiguity_gap = CLA - accuracy``.
* **TWA skill** = ``(TWA - TWA_chance) / (1 - TWA_chance)`` where ``TWA_chance`` is the TWA of a
  uniformly random category prediction for the same true labels. The tree is shallow, so raw TWA
  has a high floor; skill is 0 at chance and 1 for exact predictions.
* **Retention** ``R(d) = min(M(d) / M(d_max), 1)`` (capped, so a narrower width that beats the
  widest is not rewarded); **AURC** the normalized trapezoid area under R over ``log2 d``;
  **d95** the smallest width with ``R >= 0.95``.
* **HACE** = ``AURC(skill) * skill(d_max)``: good, stays good under compression, and errs mildly.
* **TAS** (taxonomy alignment): Spearman rho between pairwise cosine distances of the train
  class centroids and the taxonomy tree distances, plus silhouette scores for group and category
  labels. Classifier-free: it measures whether the geometry encodes the hierarchy.
* **CDI** (classifier dependence index) = ``(max_c M - min_c M) / max_c M`` across classifiers,
  and the linear-probe gap ``M(non-linear) - M(logreg)``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]

CURVE_KEY = ["embedder", "reduction", "classifier"]
NONLINEAR = ("mlp", "xgboost", "random_forest")
RETENTION_TARGET = 0.95


# --------------------------------------------------------------------------- taxonomy distances


def _root_path(node_id: str, parents: Mapping[str, str | None]) -> tuple[str, ...]:
    path = [node_id]
    seen = {node_id}
    while parents.get(path[-1]) is not None:
        parent = parents[path[-1]]
        if parent is None or parent in seen:  # defensive: malformed cycle
            break
        path.append(parent)
        seen.add(parent)
    return tuple(reversed(path))


def read_taxonomy_parents(path: Path) -> dict[str, str | None]:
    """``{node id: parent id}`` from the taxonomy artifact (groups have parent ``None``)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {str(n["id"]): (None if n["parent"] is None else str(n["parent"])) for n in raw["nodes"]}


def tree_distance_matrix(
    names: Sequence[str], parents: Mapping[str, str | None]
) -> tuple[FloatArray, float]:
    """Pairwise tree distances (number of edges on the path) between named taxonomy nodes.

    Returns ``(matrix [K, K], max_dist)``. Names missing from the taxonomy are treated as
    maximally distant from everything else (distance ``max_dist``), so a prediction involving
    them never earns partial credit.
    """
    k = len(names)
    paths = [_root_path(n, parents) if n in parents else None for n in names]
    dist = np.zeros((k, k), dtype=np.float64)
    known_max = 0.0
    for i in range(k):
        for j in range(i + 1, k):
            a, b = paths[i], paths[j]
            if a is None or b is None:
                continue
            common = 0
            for x, y in zip(a, b, strict=False):
                if x != y:
                    break
                common += 1
            d = float(len(a) + len(b) - 2 * common)
            dist[i, j] = dist[j, i] = d
            known_max = max(known_max, d)
    max_dist = known_max if known_max > 0 else 1.0
    for i in range(k):
        for j in range(k):
            if i != j and (paths[i] is None or paths[j] is None):
                dist[i, j] = max_dist
    return dist, max_dist


# --------------------------------------------------------------------------- per-cell metrics


def taxonomy_weighted_accuracy(
    y_true: IntArray, y_pred: IntArray, dist: FloatArray, max_dist: float
) -> float:
    """``1 - mean(tree distance between truth and prediction) / max_dist`` (1.0 = all exact)."""
    if y_true.size == 0:
        return float("nan")
    return float(1.0 - dist[y_true, y_pred].mean() / max_dist)


def twa_chance(y_true: IntArray, dist: FloatArray, max_dist: float) -> float:
    """TWA of a uniformly random category prediction for these true labels."""
    if y_true.size == 0:
        return float("nan")
    return float(1.0 - dist[y_true].mean() / max_dist)


def twa_skill(twa: float, chance: float) -> float:
    """TWA rescaled so chance level is 0 and exact predictions are 1."""
    if not chance < 1.0:
        return float("nan")
    return (twa - chance) / (1.0 - chance)


def cross_list_sets(
    categories: Sequence[Sequence[str]], index: Mapping[str, int]
) -> list[frozenset[int]]:
    """Per paper: ids of every listed category that is part of the label space."""
    return [frozenset(index[c] for c in cats if c in index) for cats in categories]


def cross_list_accuracy(
    y_true: IntArray, y_pred: IntArray, allowed: Sequence[frozenset[int]]
) -> float:
    """Share of papers whose prediction is the primary label or any cross-listed category."""
    if y_true.size == 0:
        return float("nan")
    hits = [int(p == t or p in extra) for t, p, extra in zip(y_true, y_pred, allowed, strict=True)]
    return float(np.mean(hits))


def cell_metrics(
    y_true: IntArray,
    y_pred: IntArray,
    allowed: Sequence[frozenset[int]],
    dist: FloatArray,
    max_dist: float,
) -> dict[str, float]:
    """TWA, its chance-corrected skill, CLA and the ambiguity gap for one cell's test predictions."""
    accuracy = float((y_true == y_pred).mean()) if y_true.size else float("nan")
    cla = cross_list_accuracy(y_true, y_pred, allowed)
    twa = taxonomy_weighted_accuracy(y_true, y_pred, dist, max_dist)
    return {
        "twa": twa,
        "twa_skill": twa_skill(twa, twa_chance(y_true, dist, max_dist)),
        "cla": cla,
        "ambiguity_gap": cla - accuracy,
        "mean_tree_distance": float(dist[y_true, y_pred].mean()) if y_true.size else float("nan"),
    }


# --------------------------------------------------------------------------- curves


def retention(values: Sequence[float]) -> FloatArray:
    """``min(M(d) / M(d_max), 1)`` where ``d_max`` is the last (widest) entry."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not arr[-1] > 0:
        return np.full(arr.shape, np.nan)
    return np.asarray(np.minimum(arr / arr[-1], 1.0), dtype=np.float64)


def aurc(dims: Sequence[int], values: Sequence[float]) -> float:
    """Area under the retention curve over ``log2 d``, divided by the log2-width of the range.

    1.0 means the narrowest prefix already retains everything; a curve that only recovers at the
    widest width scores near 0. Retention is capped at 1, so the score never exceeds 1. ``nan`` for fewer than two widths.
    """
    if len(dims) < 2:
        return float("nan")
    x = np.log2(np.asarray(dims, dtype=np.float64))
    r = retention(values)
    if np.isnan(r).any() or x[-1] == x[0]:
        return float("nan")
    area = float(np.sum((r[1:] + r[:-1]) / 2.0 * np.diff(x)))
    return area / float(x[-1] - x[0])


def smallest_width_reaching(
    dims: Sequence[int], values: Sequence[float], target: float = RETENTION_TARGET
) -> float:
    """Smallest ``d`` with ``R(d) >= target``; ``nan`` when the curve never gets there."""
    r = retention(values)
    for d, value in zip(dims, r, strict=True):
        if value >= target:
            return float(d)
    return float("nan")


def hace(dims: Sequence[int], skill_values: Sequence[float]) -> float:
    """Hierarchy-Aware Compression Efficiency: ``AURC(skill) * skill(d_max)``.

    ``skill_values`` is the chance-corrected TWA per width (see ``twa_skill``).
    """
    if not len(skill_values):
        return float("nan")
    return aurc(dims, skill_values) * float(skill_values[-1])


def _unique_rows(frame: pd.DataFrame, columns: list[str]) -> list[tuple[Any, ...]]:
    """Distinct value tuples of ``columns`` in sorted order (typed stand-in for ``groupby``)."""
    unique = frame[columns].drop_duplicates().sort_values(columns)
    return [tuple(row) for row in unique.itertuples(index=False, name=None)]


def build_curves(summary: pd.DataFrame) -> pd.DataFrame:
    """One row per (embedder, reduction, classifier): AURC/d95 for macro-F1 and TWA, and HACE.

    ``summary`` holds one row per (embedder, reduction, classifier, dim) with mean ``test_macro_f1``,
    ``twa`` and ``twa_skill`` columns (mean over seeds). HACE is built on ``twa_skill``.
    """
    rows: list[dict[str, Any]] = []
    for embedder, reduction, classifier in _unique_rows(summary, CURVE_KEY):
        group = summary[
            (summary["embedder"] == embedder)
            & (summary["reduction"] == reduction)
            & (summary["classifier"] == classifier)
        ]
        ordered = group.sort_values("dim")
        dims = ordered["dim"].astype(int).tolist()
        f1 = ordered["test_macro_f1"].astype(float).tolist()
        twa = ordered["twa"].astype(float).tolist()
        skill = ordered["twa_skill"].astype(float).tolist()
        rows.append(
            {
                "embedder": embedder,
                "reduction": reduction,
                "classifier": classifier,
                "min_dim": dims[0],
                "max_dim": dims[-1],
                "f1_max": f1[-1],
                "twa_max": twa[-1],
                "twa_skill_max": skill[-1],
                "aurc_f1": aurc(dims, f1),
                "d95_f1": smallest_width_reaching(dims, f1),
                "aurc_twa": aurc(dims, twa),
                "d95_twa": smallest_width_reaching(dims, twa),
                "aurc_twa_skill": aurc(dims, skill),
                "hace": hace(dims, skill),
            }
        )
    return pd.DataFrame(rows)


def classifier_dependence(summary: pd.DataFrame, metric: str = "test_macro_f1") -> pd.DataFrame:
    """CDI and the linear-probe gap per (embedder, reduction, dim)."""
    rows: list[dict[str, Any]] = []
    for embedder, reduction, dim in _unique_rows(summary, ["embedder", "reduction", "dim"]):
        group = summary[
            (summary["embedder"] == embedder)
            & (summary["reduction"] == reduction)
            & (summary["dim"] == dim)
        ]
        values = group.set_index("classifier")[metric].astype(float)
        best, worst = float(values.max()), float(values.min())
        nonlinear = [values[c] for c in NONLINEAR if c in values.index]
        gap = (
            float(max(nonlinear) - values["logreg"])
            if nonlinear and "logreg" in values.index
            else float("nan")
        )
        rows.append(
            {
                "embedder": embedder,
                "reduction": reduction,
                "dim": int(dim),
                "best": best,
                "worst": worst,
                "cdi": (best - worst) / best if best > 0 else float("nan"),
                "linear_probe_gap": gap,
            }
        )
    return pd.DataFrame(rows)


def pareto_flags(bytes_per_paper: Sequence[float], score: Sequence[float]) -> list[bool]:
    """True for rows no other row beats on both size (smaller) and score (larger)."""
    b = np.asarray(bytes_per_paper, dtype=np.float64)
    s = np.asarray(score, dtype=np.float64)
    flags: list[bool] = []
    for i in range(len(b)):
        dominated = bool(
            np.any((b <= b[i]) & (s >= s[i]) & ((b < b[i]) | (s > s[i])) & ~np.isnan(s))
        )
        flags.append(not dominated and not np.isnan(s[i]))
    return flags


# --------------------------------------------------------------------------- taxonomy alignment


def taxonomy_alignment(
    x_train: NDArray[np.floating[Any]],
    y_category: IntArray,
    y_group: IntArray,
    dist: FloatArray,
    *,
    seed: int = 0,
    max_silhouette_rows: int = 4000,
) -> dict[str, float]:
    """Does the embedding geometry mirror the taxonomy? Classifier-free.

    ``x_train`` are the (unit-norm) train embeddings at one width with labels for the same rows.
    Class centroids are re-normalized; the Spearman correlation is taken between the pairwise
    centroid cosine distances and the tree distances of the same category pairs. Silhouette scores
    (cosine) are reported for group labels and for category labels on a seeded subsample.
    """
    from scipy.stats import spearmanr
    from sklearn.metrics import silhouette_score

    out = {
        "tas_spearman": float("nan"),
        "silhouette_group": float("nan"),
        "silhouette_category": float("nan"),
    }
    classes = np.unique(y_category)
    if classes.size >= 3:
        centroids = np.stack([x_train[y_category == c].mean(axis=0) for c in classes])
        centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
        cosine = 1.0 - centroids @ centroids.T
        rows, cols = np.triu_indices(classes.size, k=1)
        geometric = cosine[rows, cols]
        tree = dist[classes[rows], classes[cols]]
        if np.ptp(tree) > 0 and np.ptp(geometric) > 0:
            out["tas_spearman"] = float(spearmanr(geometric, tree).statistic)

    rng = np.random.default_rng(seed)
    n = x_train.shape[0]
    pick = np.sort(rng.choice(n, size=min(n, max_silhouette_rows), replace=False))
    for name, labels in (("silhouette_group", y_group), ("silhouette_category", y_category)):
        sub = labels[pick]
        if 2 <= np.unique(sub).size < sub.size:
            out[name] = float(silhouette_score(x_train[pick], sub, metric="cosine"))
    return out


# --------------------------------------------------------------------------- run-directory driver


def _read_manifest_categories(manifest_pkl: Path, split: str) -> list[list[str]]:
    frame: pd.DataFrame = pd.read_pickle(manifest_pkl)
    rows = frame[frame["split"] == split].reset_index(drop=True)
    out: list[list[str]] = []
    for primary, cats in zip(rows["primary_category"], rows["categories"], strict=True):
        listed = [str(c) for c in cats] if isinstance(cats, (list, tuple)) else []
        out.append([str(primary), *listed])
    return out


def per_cell_table(
    ok: pd.DataFrame,
    run_dir: Path,
    *,
    y_true_all: IntArray,
    mask: NDArray[np.bool_],
    allowed_all: Sequence[frozenset[int]],
    dist: FloatArray,
    max_dist: float,
) -> pd.DataFrame:
    """TWA/CLA for every successful cell that has saved predictions."""
    keep = np.flatnonzero(mask)
    y_true = y_true_all[keep]
    allowed = [allowed_all[int(i)] for i in keep]
    rows: list[dict[str, Any]] = []
    for cell_id in ok["cell_id"]:
        path = run_dir / "predictions" / f"{cell_id}.npz"
        if not path.is_file():
            logger.warning("No saved predictions for %s; skipped", cell_id)
            continue
        with np.load(path) as z:
            y_pred = z["y_pred"].astype(np.int64)
        if y_pred.shape[0] != mask.shape[0]:
            logger.warning(
                "%s: %d predictions for %d test rows; skipped",
                cell_id,
                y_pred.shape[0],
                mask.shape[0],
            )
            continue
        rows.append(
            {"cell_id": cell_id, **cell_metrics(y_true, y_pred[keep], allowed, dist, max_dist)}
        )
    return pd.DataFrame(rows)


def compute_alignment_table(
    cfg: Any,
    run_dir: Path,
    y_category: IntArray,
    y_group: IntArray,
    train_mask: NDArray[np.bool_],
    dist: FloatArray,
) -> pd.DataFrame:
    """TAS and silhouettes for every cached embedder, reduction and configured width."""
    from arxiv_mrl.benchmark.embedding_store import load_embedding_set
    from arxiv_mrl.benchmark.reduction import Reducer

    rows: list[dict[str, Any]] = []
    for spec in cfg.embedders:
        es = load_embedding_set(run_dir, spec.label)
        if es is None:
            continue
        nested = spec.is_nested(es.nested)
        for reduction in ("prefix",) if nested else cfg.reductions:
            train = np.asarray(es.train)
            tiny = train[:1]
            reducer = Reducer(train, tiny, tiny, strategy=reduction, seed=0)
            for dim in cfg.dimensions:
                if dim > reducer.max_dim:
                    continue
                x = reducer.get(dim)[0][train_mask]
                scores = taxonomy_alignment(x, y_category[train_mask], y_group[train_mask], dist)
                rows.append({"embedder": spec.label, "reduction": reduction, "dim": dim, **scores})
    return pd.DataFrame(rows)


def compute_custom_metrics(
    cfg: Any,
    *,
    run_dir: Path,
    processed_dir: Path,
    taxonomy_file: Path,
    with_alignment: bool = True,
) -> dict[str, pd.DataFrame]:
    """Compute every E4 table for a finished run and write them next to ``results.csv``."""
    from arxiv_mrl.benchmark.aggregate import load_results
    from arxiv_mrl.benchmark.data import load_cached_targets

    ok, _failed = load_results(run_dir)
    if ok.empty:
        raise FileNotFoundError(f"No successful cells in {run_dir}/results; run `bench run-cells`")
    data = load_cached_targets(run_dir)
    if data is None:
        raise FileNotFoundError(f"{run_dir}/labels.npz missing; run `bench run-cells` first")

    names = data.category_names
    dist, max_dist = tree_distance_matrix(names, read_taxonomy_parents(taxonomy_file))
    index = {n: i for i, n in enumerate(names)}
    allowed = cross_list_sets(
        _read_manifest_categories(processed_dir / "manifest.pkl", "test"), index
    )
    if len(allowed) != len(data.test):
        raise ValueError(
            f"manifest has {len(allowed)} test papers but the label cache has {len(data.test)}; "
            "re-run preprocessing and `bench run-cells`"
        )

    cells = per_cell_table(
        ok,
        run_dir,
        y_true_all=data.test.category,
        mask=data.test.category_mask,
        allowed_all=allowed,
        dist=dist,
        max_dist=max_dist,
    )
    merged = ok.merge(cells, on="cell_id", how="inner")
    value_cols = ["test_macro_f1", "twa", "twa_skill", "cla", "ambiguity_gap", "bytes_per_paper"]
    summary = merged.groupby([*CURVE_KEY, "dim"], sort=True)[value_cols].mean().reset_index()
    summary["pareto_f1_vs_bytes"] = pareto_flags(
        summary["bytes_per_paper"].tolist(), summary["test_macro_f1"].tolist()
    )

    tables = {
        "custom_cells": cells,
        "custom_summary": summary,
        "custom_curves": build_curves(summary),
        "custom_cdi": classifier_dependence(summary),
    }
    if with_alignment:
        tables["custom_alignment"] = compute_alignment_table(
            cfg,
            run_dir,
            data.train.category,
            data.train.group,
            data.train.category_mask & data.train.group_mask,
            dist,
        )
    for name, frame in tables.items():
        frame.to_csv(run_dir / f"{name}.csv", index=False)
    (run_dir / "custom_metrics.md").write_text(render_markdown(tables), encoding="utf-8")
    return tables


# --------------------------------------------------------------------------- report


def render_markdown(tables: Mapping[str, pd.DataFrame]) -> str:
    from arxiv_mrl.benchmark.aggregate import md_table

    parts = ["# Custom metrics\n"]
    curves = tables.get("custom_curves")
    if curves is not None and not curves.empty:
        best = curves.sort_values("hace", ascending=False).head(15)
        parts += [
            "## Leaderboard by HACE (compression-robust, mild errors)\n",
            "`HACE = AURC(skill) * skill(d_max)`, where `skill` is TWA rescaled so chance = 0 and "
            "exact = 1; retention is capped at 1. Components shown alongside.\n",
            md_table(
                best[
                    [
                        "embedder",
                        "reduction",
                        "classifier",
                        "hace",
                        "aurc_twa_skill",
                        "twa_skill_max",
                        "twa_max",
                        "aurc_f1",
                        "d95_f1",
                        "d95_twa",
                        "f1_max",
                    ]
                ]
            ),
        ]
    summary = tables.get("custom_summary")
    if summary is not None and not summary.empty:
        top = summary.sort_values("test_macro_f1", ascending=False).head(15)
        parts += [
            "## Error severity and ambiguity (top macro-F1 cells)\n",
            "`twa` partial credit by taxonomy distance; `cla` counts cross-listed categories as "
            "correct; `ambiguity_gap = cla - accuracy`.\n",
            md_table(
                top[
                    [
                        "embedder",
                        "reduction",
                        "classifier",
                        "dim",
                        "test_macro_f1",
                        "twa",
                        "twa_skill",
                        "cla",
                        "ambiguity_gap",
                    ]
                ]
            ),
            "## Pareto frontier: macro-F1 vs bytes per paper\n",
            md_table(
                summary[summary["pareto_f1_vs_bytes"]].sort_values("bytes_per_paper")[
                    [
                        "embedder",
                        "reduction",
                        "classifier",
                        "dim",
                        "bytes_per_paper",
                        "test_macro_f1",
                    ]
                ]
            ),
        ]
    cdi = tables.get("custom_cdi")
    if cdi is not None and not cdi.empty:
        parts += ["## Classifier dependence index\n", md_table(cdi.sort_values("cdi").head(20))]
    alignment = tables.get("custom_alignment")
    if alignment is not None and not alignment.empty:
        parts += ["## Taxonomy alignment (TAS) by width\n", md_table(alignment)]
    return "\n".join(parts)
