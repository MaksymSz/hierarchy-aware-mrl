"""Matplotlib plot-generation functions for the EDA report."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message=".*Tight layout not applied.*")


def plot_corpus_demographics(
    records: Sequence[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot domain x split demographics and publication year distribution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    rows = []
    years = []
    for r in records:
        domain = r.get("domain", "unknown")
        split = r.get("split", "train")
        rows.append({"domain": domain, "split": split})
        sub = str(r.get("submitted_at", ""))[:4]
        if sub.isdigit():
            years.append(int(sub))

    df = pd.DataFrame(rows)
    if not df.empty and "domain" in df.columns and "split" in df.columns:
        pivot = pd.crosstab(df["domain"], df["split"])
        pivot.plot(kind="bar", stacked=True, ax=ax1, colormap="viridis", edgecolor="black", alpha=0.85)
        ax1.set_title("Papers per Domain × Split", fontsize=12, fontweight="bold")
        ax1.set_ylabel("Paper Count", fontsize=11)
        ax1.set_xlabel("Domain", fontsize=11)
        ax1.tick_params(axis="x", rotation=45)
        ax1.grid(axis="y", linestyle="--", alpha=0.5)
    else:
        ax1.text(0.5, 0.5, "No split data", ha="center")

    if years:
        yr_counts = Counter(years)
        sorted_yrs = sorted(yr_counts.keys())
        counts = [yr_counts[y] for y in sorted_yrs]
        ax2.bar(sorted_yrs, counts, color="#008080", edgecolor="black", alpha=0.85)
        ax2.set_title("Submission Year Distribution", fontsize=12, fontweight="bold")
        ax2.set_ylabel("Paper Count", fontsize=11)
        ax2.set_xlabel("Year", fontsize=11)
        ax2.tick_params(axis="x", rotation=45)
        ax2.grid(axis="y", linestyle="--", alpha=0.5)
    else:
        ax2.text(0.5, 0.5, "No date data", ha="center")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_class_distributions(
    records: Sequence[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot hierarchical class distributions on log scale."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    cat_counts: Counter[str] = Counter()
    grp_counts: Counter[str] = Counter()

    for r in records:
        cat = str(r.get("primary_category", "unknown"))
        cat_counts[cat] += 1
        grp = cat.split(".")[0]
        grp_counts[grp] += 1

    # Groups
    sorted_grps = sorted(grp_counts.items(), key=lambda x: -x[1])
    g_names = [g[0] for g in sorted_grps]
    g_vals = [g[1] for g in sorted_grps]
    ax1.bar(g_names, g_vals, color="#483d8b", edgecolor="black", alpha=0.85)
    ax1.set_title("Top-Level Group Distribution (Log Scale)", fontsize=12, fontweight="bold")
    ax1.set_yscale("log")
    ax1.set_ylabel("Paper Count (log)", fontsize=11)
    ax1.tick_params(axis="x", rotation=45)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    # Categories (top 20)
    top_cats = sorted(cat_counts.items(), key=lambda x: -x[1])[:20]
    c_names = [c[0] for c in top_cats]
    c_vals = [c[1] for c in top_cats]
    ax2.bar(c_names, c_vals, color="#2e8b57", edgecolor="black", alpha=0.85)
    ax2.set_title("Top 20 Primary Categories (Log Scale)", fontsize=12, fontweight="bold")
    ax2.set_yscale("log")
    ax2.set_ylabel("Paper Count (log)", fontsize=11)
    ax2.tick_params(axis="x", rotation=60, labelsize=9)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_token_length_distributions(
    views_tokens: dict[str, list[list[str]]],
    output_path: Path,
) -> Path:
    """Plot token length distributions across views."""
    fig, ax = plt.subplots(figsize=(9, 5))

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for idx, (view_name, doc_tokens) in enumerate(views_tokens.items()):
        lengths = [len(doc) for doc in doc_tokens]
        if not lengths:
            continue
        c = colors[idx % len(colors)]
        ax.hist(
            lengths,
            bins=30,
            density=True,
            alpha=0.45,
            label=f"{view_name} (mean={np.mean(lengths):.1f})",
            color=c,
            edgecolor=c,
        )

    ax.set_title("Token Length Distribution per Document View", fontsize=12, fontweight="bold")
    ax.set_xlabel("Tokens per Abstract", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(linestyle="--", alpha=0.5)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_zipf_analysis(
    rank_freq: Sequence[dict[str, Any]],
    fit: dict[str, float],
    outliers: Sequence[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot Zipf's Law log-log regression with highlighted outliers."""
    fig, ax = plt.subplots(figsize=(9, 5.5))

    if not rank_freq:
        ax.text(0.5, 0.5, "No token data", ha="center")
        plt.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    ranks = np.array([float(item["rank"]) for item in rank_freq])
    freqs = np.array([float(item["frequency"]) for item in rank_freq])

    ax.scatter(ranks, freqs, s=12, alpha=0.6, color="#1f77b4", label="Observed Terms")

    slope = fit["slope"]
    intercept = fit["intercept"]
    fit_freqs = np.exp(slope * np.log(ranks) + intercept)
    ax.plot(
        ranks,
        fit_freqs,
        color="#d62728",
        linewidth=2,
        label=f"Zipf Fit (slope={slope:.2f}, R²={fit['r_squared']:.3f})",
    )

    if outliers:
        top_outliers = outliers[:6]
        o_ranks = [float(o["rank"]) for o in top_outliers]
        o_freqs = [float(o["frequency"]) for o in top_outliers]
        ax.scatter(
            o_ranks,
            o_freqs,
            color="#ff7f0e",
            s=40,
            edgecolor="black",
            zorder=5,
            label="Anomalous Terms (>2σ)",
        )
        for o in top_outliers:
            ax.annotate(
                o["token"],
                xy=(o["rank"], o["frequency"]),
                xytext=(o["rank"] * 1.3, o["frequency"] * 1.3),
                fontsize=8,
                arrowprops=dict(arrowstyle="->", color="black", lw=0.7),
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Word Rank (log scale)", fontsize=11)
    ax.set_ylabel("Word Frequency (log scale)", fontsize=11)
    ax.set_title("Zipf's Law Rank-Frequency Diagnostics", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_category_vocab_similarity(
    jaccard_mat: np.ndarray,
    df_bonus_mat: np.ndarray,
    categories: list[str],
    output_path: Path,
) -> Path:
    """Plot side-by-side heatmaps of Jaccard vs. DF-Bonus vocabulary similarity."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    im1 = ax1.imshow(jaccard_mat, cmap="YlGnBu", vmin=0, vmax=1)
    ax1.set_title("Jaccard Vocabulary Similarity", fontsize=12, fontweight="bold")
    ax1.set_xticks(range(len(categories)))
    ax1.set_yticks(range(len(categories)))
    ax1.set_xticklabels(categories, rotation=90, fontsize=8)
    ax1.set_yticklabels(categories, fontsize=8)
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    im2 = ax2.imshow(df_bonus_mat, cmap="YlGnBu", vmin=0, vmax=1)
    ax2.set_title("DF-Bonus Word Count Similarity", fontsize=12, fontweight="bold")
    ax2.set_xticks(range(len(categories)))
    ax2.set_yticks(range(len(categories)))
    ax2.set_xticklabels(categories, rotation=90, fontsize=8)
    ax2.set_yticklabels(categories, fontsize=8)
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_top_tfidf_terms(
    group_top_terms: dict[str, list[tuple[str, float]]],
    output_path: Path,
) -> Path:
    """Plot top TF-IDF distinctive terms per group."""
    n_groups = len(group_top_terms)
    if n_groups == 0:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No group data", ha="center")
        plt.savefig(output_path)
        plt.close(fig)
        return output_path

    cols = min(3, n_groups)
    rows = (n_groups + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.5 * rows))
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    axes = axes.flatten()

    for idx, (grp, terms) in enumerate(group_top_terms.items()):
        ax = axes[idx]
        words = [t[0] for t in terms[:6]][::-1]
        scores = [t[1] for t in terms[:6]][::-1]
        ax.barh(words, scores, color="#3b528b", edgecolor="black", alpha=0.85)
        ax.set_title(f"Group: {grp}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Mean TF-IDF", fontsize=9)
        ax.grid(axis="x", linestyle="--", alpha=0.5)

    for idx in range(len(group_top_terms), len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_lsa_analysis(
    lsa_results: Sequence[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot LSA explained variance ratio and reconstruction RMSE vs. k."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    if not lsa_results:
        ax1.text(0.5, 0.5, "Insufficient documents for SVD", ha="center")
        ax2.text(0.5, 0.5, "Insufficient documents for SVD", ha="center")
        plt.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    ks = [item["k"] for item in lsa_results]
    exp_vars = [item["explained_variance"] for item in lsa_results]
    rmses = [item["reconstruction_rmse"] for item in lsa_results]

    ax1.plot(ks, exp_vars, marker="o", color="#2ca02c", linewidth=2)
    ax1.set_title("LSA Cumulative Explained Variance vs. Dimension k", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Target Embedding Dimension k", fontsize=11)
    ax1.set_ylabel("Explained Variance Ratio", fontsize=11)
    ax1.grid(linestyle="--", alpha=0.5)

    ax2.plot(ks, rmses, marker="s", color="#d62728", linewidth=2)
    ax2.set_title("LSA Reconstruction RMSE vs. Dimension k", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Target Embedding Dimension k", fontsize=11)
    ax2.set_ylabel("Reconstruction RMSE", fontsize=11)
    ax2.grid(linestyle="--", alpha=0.5)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_category_cooccurrence(
    categories: list[str],
    cooccur_mat: np.ndarray,
    output_path: Path,
) -> Path:
    """Plot cross-list co-occurrence heatmap."""
    fig, ax = plt.subplots(figsize=(8, 6.5))

    if not categories or cooccur_mat.size == 0 or np.sum(cooccur_mat) == 0:
        ax.text(0.5, 0.5, "No cross-listing detected", ha="center")
        plt.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    im = ax.imshow(cooccur_mat, cmap="Blues", interpolation="nearest")
    ax.set_title("Category Cross-Listing Co-Occurrence Matrix", fontsize=12, fontweight="bold")
    ax.set_xticks(range(len(categories)))
    ax.set_yticks(range(len(categories)))
    ax.set_xticklabels(categories, rotation=90, fontsize=9)
    ax.set_yticklabels(categories, fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
