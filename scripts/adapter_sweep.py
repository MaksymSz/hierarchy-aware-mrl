"""Small random hyperparameter sweep for the adapters (one base embedding, one protocol).

Each trial trains one adapter per sweep seed on the cached base embedding and scores the
validation split with a fixed logistic regression on category (macro-F1 at the narrowest and
the full width).
The objective is the mean of those two scores averaged over seeds; the test split is never read.
The sweep seeds (default 100-102) differ from the 0-2 used to report results, so the reported
numbers are not the ones the winner was selected on.

    uv run python scripts/adapter_sweep.py                       # 16 random trials + the defaults
    uv run python scripts/adapter_sweep.py --trials 20 --workers 4 --base tfidf_svd

Results: ``outputs/benchmark/<run>/sweep_<base>_<experiment>.csv`` and the best settings, printed
as an embedder ``params`` line for ``configs/benchmark_adapter*.yaml``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

# Grid around the defaults (lr 1e-3, weight_decay 1e-4, contrastive 0.5, temperature 0.1). The first
# sweep found lower contrastive weights better (0.25 > 0.5 > 1.0), so this one reaches below 0.25;
# lr 2e-3 and temperature 0.05 lost everywhere and are dropped.
SPACE: dict[str, list[Any]] = {
    "lr": [5e-4, 1e-3],
    "weight_decay": [1e-4, 1e-2],
    "contrastive": [0.05, 0.1, 0.25, 0.5],
    "con_temperature": [0.1, 0.2],
}
# Applied to every trial: lr 5e-4 was cut off by the old 60-epoch cap (best epoch ~58).
FIXED: dict[str, Any] = {"max_epochs": 100}
DEFAULTS: dict[str, Any] = {
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "contrastive": 0.5,
    "con_temperature": 0.1,
}


def candidates(trials: int, seed: int) -> list[dict[str, Any]]:
    """The defaults first (the reference), then ``trials`` distinct random grid points."""
    grid = [dict(zip(SPACE, v, strict=True)) for v in itertools.product(*SPACE.values())]
    rest = [g for g in grid if g != DEFAULTS]
    random.Random(seed).shuffle(rest)
    return [dict(DEFAULTS), *rest[:trials]]


def run_trial(job: tuple[str, str, str, dict[str, Any], int]) -> dict[str, Any]:
    """Train one adapter and score it on validation. Runs in a fresh (spawned) process."""
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import normalize

    from arxiv_mrl.benchmark.embedding_store import load_embedding_set
    from arxiv_mrl.data.taxonomy import Taxonomy
    from arxiv_mrl.training.adapter import (
        _load_preprocessing_config,
        adapter_settings,
        load_config,
        load_targets,
        train_adapter,
    )
    from arxiv_mrl.training.datamodule import class_weight_tensors, resolve_dataset_paths

    run, base_label, experiment, params, seed = job
    run_dir = ROOT / "outputs" / "benchmark" / run
    base = load_embedding_set(run_dir, base_label)
    if base is None:
        raise FileNotFoundError(f"No base embedding {base_label!r} in {run_dir}")
    project = load_config(ROOT, experiment)
    paths = resolve_dataset_paths(project, ROOT)
    label_maps = json.loads(paths.label_maps.read_text(encoding="utf-8"))
    taxonomy = Taxonomy.from_json(paths.taxonomy)
    targets = load_targets(ROOT, project, run_dir)
    train = targets["train"]
    counts = {
        lv: Counter(train["targets"][lv][train["masks"][lv]].tolist())
        for lv in project.experiment.head_levels
    }
    imbalance = _load_preprocessing_config(ROOT).get("imbalance", {})
    weights = class_weight_tensors(
        counts,
        label_maps,
        method=imbalance.get("class_weight", "effective_number"),
        beta=float(imbalance.get("effective_number_beta", 0.999)),
    )
    settings = adapter_settings({**FIXED, **params, "seed": seed})
    embedded, report = train_adapter(
        base, targets, project.experiment, taxonomy, label_maps, weights, settings
    )

    def split(name: str) -> tuple[Any, Any]:
        mask = targets[name]["masks"]["category"].numpy()
        return targets[name]["targets"]["category"].numpy()[mask], mask

    y_train, m_train = split("train")
    y_val, m_val = split("val")
    scores = {}
    widths = (min(report["dimensions"]), max(report["dimensions"]))
    for d in widths:
        x_train = normalize(embedded["train"][:, :d])[m_train]
        x_val = normalize(embedded["val"][:, :d])[m_val]
        clf = LogisticRegression(C=10.0, max_iter=300, class_weight="balanced")
        clf.fit(x_train, y_train)
        scores[d] = float(f1_score(y_val, clf.predict(x_val), average="macro"))
    del torch, np
    return {
        **params,
        "seed": seed,
        "f1_narrow": scores[widths[0]],
        "f1_full": scores[widths[1]],
        "best_epoch": report["best_epoch"],
        "val_loss": report["best_val_loss"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", default="adapter", help="benchmark run holding the base embedding")
    parser.add_argument("--base", default="minilm", help="base embedding label")
    parser.add_argument("--experiment", default="hierarchy_mrl")
    parser.add_argument("--trials", type=int, default=16, help="random grid points (+ defaults)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sample-seed", type=int, default=0)
    args = parser.parse_args(argv)

    import multiprocessing as mp

    import pandas as pd

    configs = candidates(args.trials, args.sample_seed)
    jobs = [
        (args.run, args.base, args.experiment, c, s) for c in configs for s in args.seeds
    ]
    print(f"{len(configs)} configs x {len(args.seeds)} seeds = {len(jobs)} adapters", flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        rows = list(pool.map(run_trial, jobs))

    frame = pd.DataFrame(rows)
    keys = list(SPACE)
    summary = (
        frame.groupby(keys, as_index=False)[["f1_narrow", "f1_full", "best_epoch"]]
        .mean()
        .assign(objective=lambda d: (d.f1_narrow + d.f1_full) / 2)
        .sort_values("objective", ascending=False)
    )
    out = ROOT / "outputs" / "benchmark" / args.run / f"sweep_{args.base}_{args.experiment}.csv"
    summary.to_csv(out, index=False)
    pd.set_option("display.width", 160)
    print(summary.round(4).to_string(index=False))
    default_row = summary[(summary[keys] == pd.Series(DEFAULTS)).all(axis=1)].iloc[0]
    best = summary.iloc[0]
    print(
        f"\ndefaults: objective {default_row.objective:.4f}   best: {best.objective:.4f} "
        f"(gain {best.objective - default_row.objective:+.4f}; seed noise is about 0.01)"
    )
    params = {k: (int(best[k]) if k == "best_epoch" else float(best[k])) for k in keys}
    print(f'\nparams: {json.dumps({**params, "seed": 0})}   # written to {out}')
    return 0


if __name__ == "__main__":
    sys.exit(main())
