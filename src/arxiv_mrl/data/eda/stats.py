"""Vocabulary statistics & Zipf's law analysis primitives."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np


def per_view_rank_frequency(
    tokens: Sequence[Sequence[str]],
) -> list[dict[str, Any]]:
    """Compute the rank-frequency table across documents.

    Returns a list of dicts ordered by rank:
    [{"rank": 1, "token": "the", "count": 12000, "frequency": 0.071}, ...]
    """
    total_counter: Counter[str] = Counter()
    for doc in tokens:
        total_counter.update(doc)

    if not total_counter:
        return []

    total_tokens = sum(total_counter.values())
    sorted_items = sorted(total_counter.items(), key=lambda x: (-x[1], x[0]))

    results: list[dict[str, Any]] = []
    for rank, (word, count) in enumerate(sorted_items, start=1):
        results.append(
            {
                "rank": rank,
                "token": word,
                "count": count,
                "frequency": float(count / total_tokens),
            }
        )
    return results


def zipf_fit(
    rank_freq: Sequence[dict[str, Any]],
) -> dict[str, float]:
    """Fit Zipf's Law power-law on rank-frequency data via log-log linear regression.

    log(frequency) = slope * log(rank) + intercept.
    Under Zipf's ideal law, slope ≈ -1.0.

    Returns:
        dict with slope, intercept, r_squared, std_residual.
    """
    if len(rank_freq) < 2:
        return {
            "slope": 0.0,
            "intercept": 0.0,
            "r_squared": 0.0,
            "std_residual": 0.0,
        }

    ranks = np.array([float(item["rank"]) for item in rank_freq])
    freqs = np.array([float(item["frequency"]) for item in rank_freq])

    valid_mask = (ranks > 0) & (freqs > 0)
    if not np.any(valid_mask) or np.sum(valid_mask) < 2:
        return {
            "slope": 0.0,
            "intercept": 0.0,
            "r_squared": 0.0,
            "std_residual": 0.0,
        }

    log_r = np.log(ranks[valid_mask])
    log_f = np.log(freqs[valid_mask])

    slope, intercept = np.polyfit(log_r, log_f, deg=1)
    fitted = slope * log_r + intercept
    residuals = log_f - fitted

    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((log_f - np.mean(log_f)) ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    std_residual = float(np.std(residuals))

    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r_squared),
        "std_residual": float(std_residual),
    }


def zipf_outliers(
    rank_freq: Sequence[dict[str, Any]],
    fit: dict[str, float],
    sigma: float = 2.0,
) -> list[dict[str, Any]]:
    """Find anomalous terms whose residual from the Zipf fit exceeds sigma * std_residual."""
    std_res = fit.get("std_residual", 0.0)
    slope = fit.get("slope", 0.0)
    intercept = fit.get("intercept", 0.0)

    if std_res <= 0.0 or not rank_freq:
        return []

    threshold = sigma * std_res
    outliers: list[dict[str, Any]] = []

    for item in rank_freq:
        rank = float(item["rank"])
        freq = float(item["frequency"])
        if rank <= 0 or freq <= 0:
            continue
        log_r = np.log(rank)
        log_f = np.log(freq)
        expected_log_f = slope * log_r + intercept
        residual = log_f - expected_log_f

        if abs(residual) > threshold:
            outliers.append(
                {
                    "rank": item["rank"],
                    "token": item["token"],
                    "count": item["count"],
                    "frequency": freq,
                    "expected_frequency": float(np.exp(expected_log_f)),
                    "residual": float(residual),
                }
            )

    outliers.sort(key=lambda x: abs(x["residual"]), reverse=True)
    return outliers


def vocab_vs_min_df(
    token_lists: Sequence[Sequence[str]],
    min_dfs: Sequence[int] | None = None,
) -> dict[int, int]:
    """Compute vocabulary size at various min_df document-frequency thresholds."""
    if min_dfs is None:
        min_dfs = [1, 2, 3, 5, 10, 20, 50]

    doc_counts: Counter[str] = Counter()
    for doc in token_lists:
        doc_counts.update(set(doc))

    df_values = list(doc_counts.values())
    results: dict[int, int] = {}
    for cutoff in min_dfs:
        results[cutoff] = sum(1 for df in df_values if df >= cutoff)
    return results


def type_token_ratio(token_lists: Sequence[Sequence[str]]) -> float:
    """Type-Token Ratio (TTR): unique vocabulary types / total token count."""
    total_tokens = sum(len(doc) for doc in token_lists)
    if total_tokens == 0:
        return 0.0
    unique_types = len({token for doc in token_lists for token in doc})
    return float(unique_types / total_tokens)


def oov_rate(
    eval_token_lists: Sequence[Sequence[str]],
    train_vocab: set[str] | Sequence[str],
) -> float:
    """Compute out-of-vocabulary (OOV) token fraction on eval split against train vocabulary."""
    vocab_set = set(train_vocab) if not isinstance(train_vocab, set) else train_vocab
    total_tokens = sum(len(doc) for doc in eval_token_lists)
    if total_tokens == 0:
        return 0.0
    oov_tokens = sum(1 for doc in eval_token_lists for token in doc if token not in vocab_set)
    return float(oov_tokens / total_tokens)
