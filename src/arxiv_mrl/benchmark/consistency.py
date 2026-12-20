"""Hierarchical consistency of stored embeddings, measured with one linear probe per level.

The benchmark classifiers predict categories only, so the repo's ``hierarchical_consistency``
(fraction of independently predicted group/archive/category paths that are legal taxonomy paths)
cannot be read off the grid. Here a logistic-regression probe is fitted per level on the *train*
split of each embedding, the three predictions are assembled into a path per test paper, and the
path is checked against the taxonomy. The probe is identical for every embedding, so differences
come from the embedding and not from a trained head.

    uv run python -m arxiv_mrl.benchmark.consistency --config configs/benchmark_adapter.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from arxiv_mrl.benchmark.config import load_benchmark_config
from arxiv_mrl.benchmark.embedding_store import load_embedding_set
from arxiv_mrl.benchmark.reduction import Reducer
from arxiv_mrl.data.taxonomy import Taxonomy
from arxiv_mrl.evaluation.metrics import hierarchical_consistency, predicted_paths
from arxiv_mrl.training.adapter import load_targets
from arxiv_mrl.training.datamodule import resolve_dataset_paths
from arxiv_mrl.utils.config import load_config

logger = logging.getLogger(__name__)

LEVELS = ("group", "archive", "category")


def _fit_predict(
    x_train: NDArray[np.float32],
    y_train: NDArray[np.int64],
    mask_train: NDArray[np.bool_],
    x_test: NDArray[np.float32],
    c: float,
) -> NDArray[np.int64]:
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(C=c, max_iter=200).fit(x_train[mask_train], y_train[mask_train])
    return np.asarray(model.classes_)[model.predict(x_test)].astype(np.int64)


def probe_consistency(
    splits: tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]],
    targets: dict[str, dict[str, np.ndarray]],
    id_to_label: dict[str, dict[int, str]],
    taxonomy: Taxonomy,
    *,
    c: float = 1.0,
) -> dict[str, float]:
    """Consistency and per-level accuracy of linear probes on one (reduced) embedding."""
    x_train, _, x_test = splits
    preds = {
        level: _fit_predict(
            x_train,
            targets["train"]["targets"][level],
            targets["train"]["masks"][level],
            x_test,
            c,
        )
        for level in LEVELS
    }
    paths = predicted_paths(
        preds["group"].tolist(),
        preds["archive"].tolist(),
        preds["category"].tolist(),
        id_to_label,
        taxonomy,
    )
    out = {"consistency": hierarchical_consistency(paths, taxonomy)}
    for level in LEVELS:
        valid = targets["test"]["masks"][level]
        truth = targets["test"]["targets"][level]
        out[f"acc_{level}"] = float((preds[level][valid] == truth[valid]).mean())
    # Looser than a fully legal path: does the predicted category sit under the predicted group?
    out["group_category_agreement"] = float(
        np.mean([taxonomy_group(taxonomy, p[-1]) == p[0] for p in paths])
    )
    return out


def taxonomy_group(taxonomy: Taxonomy, category: str) -> str | None:
    try:
        return taxonomy.path(category)[0]
    except (KeyError, ValueError):
        return None


def run(
    config_path: Path,
    root: Path,
    widths: Sequence[int],
    reductions: Sequence[str],
    run_root: str | None = None,
) -> Path:
    cfg = load_benchmark_config(root, config_path, run_root)
    run_dir = cfg.run_dir(root)
    project = load_config(root, "baseline")
    paths = resolve_dataset_paths(project, root)
    taxonomy = Taxonomy.from_json(paths.taxonomy)
    label_maps = json.loads(paths.label_maps.read_text(encoding="utf-8"))
    id_to_label = {lv: {i: n for n, i in m.items()} for lv, m in label_maps.items()}
    raw = load_targets(root, project, run_dir)
    targets = {
        s: {
            "targets": {lv: np.asarray(raw[s]["targets"][lv]) for lv in LEVELS},
            "masks": {lv: np.asarray(raw[s]["masks"][lv]).astype(bool) for lv in LEVELS},
        }
        for s in raw
    }
    rows: list[dict[str, object]] = []
    for spec in cfg.embedders:
        emb = load_embedding_set(run_dir, spec.label)
        if emb is None:
            logger.warning("[%s] no embeddings; skipped", spec.label)
            continue
        for reduction in reductions:
            if reduction == "pca" and spec.is_nested(emb.nested):
                continue  # nested embeddings are only meaningful as prefixes
            reducer = Reducer(
                np.asarray(emb.train), np.asarray(emb.val), np.asarray(emb.test),
                strategy=reduction, seed=0,
            )
            for dim in widths:
                if dim > reducer.max_dim:
                    continue
                result = probe_consistency(reducer.get(dim), targets, id_to_label, taxonomy)
                rows.append({"embedder": spec.label, "reduction": reduction, "dim": dim, **result})
                logger.info("%s/%s/d%d %s", spec.label, reduction, dim, result)
    out = run_dir / "consistency.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--run-id", help="Run folder outputs/<run-id>/benchmark, as for `arxiv-mrl bench --run-id`"
    )
    parser.add_argument("--widths", type=int, nargs="+", default=[32, 128, 384])
    parser.add_argument("--reductions", nargs="+", default=["prefix", "pca"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run_root = f"outputs/{args.run_id}" if args.run_id else None
    print(f"Wrote {run(args.config, args.root, args.widths, args.reductions, run_root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
