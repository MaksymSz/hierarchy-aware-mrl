"""Friedman test with Nemenyi post-hoc over all (width, classifier, seed) blocks."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def nemenyi_critical_difference(k: int, n: int, alpha: float = 0.05) -> float:
    """CD = q_alpha * sqrt(k (k + 1) / (6 n)) with q from the studentized range (Demsar, 2006)."""
    from scipy.stats import studentized_range

    q = studentized_range.ppf(1 - alpha, k, np.inf) / math.sqrt(2)
    return float(q * math.sqrt(k * (k + 1) / (6 * n)))


def compare_models(ok: pd.DataFrame, metric: str = "test_macro_f1", alpha: float = 0.05) -> dict[str, Any]:
    """Rank models within every block, test for any difference, report indistinguishable pairs.

    A model is an ``embedder / reduction`` pair. A block is one (dim, classifier, seed)
    combination in which *every* model has a result; incomplete blocks are dropped so ranks are
    comparable. Needs at least 3 models and 2 complete blocks.
    """
    from scipy.stats import friedmanchisquare, rankdata

    data = ok.assign(model=ok["embedder"] + " / " + ok["reduction"])
    wide = data.pivot_table(index=["dim", "classifier", "seed"], columns="model", values=metric)
    total_blocks = len(wide)
    wide = wide.dropna()
    models = list(wide.columns)
    k, n = len(models), len(wide)
    if k < 3 or n < 2:
        return {"status": "insufficient_data", "models": k, "blocks": n, "blocks_total": total_blocks}

    ranks = np.vstack([rankdata(-row) for row in wide.to_numpy()])  # rank 1 = best
    mean_ranks = ranks.mean(axis=0)
    statistic, p_value = friedmanchisquare(*(wide[m].to_numpy() for m in models))
    cd = nemenyi_critical_difference(k, n, alpha)
    order = np.argsort(mean_ranks)
    indistinguishable = [
        [models[i], models[j]]
        for a, i in enumerate(order)
        for j in order[a + 1 :]
        if abs(mean_ranks[i] - mean_ranks[j]) < cd
    ]
    return {
        "status": "ok",
        "metric": metric,
        "alpha": alpha,
        "models": k,
        "blocks": n,
        "blocks_total": total_blocks,
        "friedman_statistic": float(statistic),
        "friedman_p_value": float(p_value),
        "nemenyi_critical_difference": cd,
        "mean_ranks": {models[i]: float(mean_ranks[i]) for i in order},
        "indistinguishable_pairs": indistinguishable,
    }


def write_significance(ok: pd.DataFrame, run_dir: Path, metric: str = "test_macro_f1") -> Path:
    result = compare_models(ok, metric)
    json_path = run_dir / "significance.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["# Statistical comparison of embedders\n"]
    if result["status"] != "ok":
        lines.append(
            f"Not enough complete blocks: {result['models']} model(s), {result['blocks']} "
            f"complete of {result['blocks_total']} block(s).\n"
        )
    else:
        lines += [
            f"Friedman test on `{metric}` over {result['blocks']} blocks "
            f"(width x classifier x seed), {result['models']} models: "
            f"chi2 = {result['friedman_statistic']:.2f}, p = {result['friedman_p_value']:.3g}.\n",
            f"Nemenyi critical difference at alpha {result['alpha']}: "
            f"{result['nemenyi_critical_difference']:.3f} rank units. "
            "Models whose mean ranks differ by less than this are not significantly different.\n",
            "| model | mean rank |",
            "|---|---|",
            *[f"| {m} | {r:.2f} |" for m, r in result["mean_ranks"].items()],
            "",
        ]
    md_path = run_dir / "significance.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path
