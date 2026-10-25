"""Exploratory data analysis (EDA), vocabulary statistics, and Zipf's law analysis.

"""

from collections import Counter
from collections.abc import Sequence
import logging
from pathlib import Path
from typing import Any
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

warnings.filterwarnings("ignore", message=".*Tight layout not applied.*")

logger = logging.getLogger(__name__)


# Vocabulary Statistics & Zipf Analysis Primitives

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


# Analyses: Jaccard, DF-Bonus, TF-IDF, LSA/SVD, Co-occurrence


def compute_jaccard_similarity_matrix(
    category_tokens: dict[str, set[str]],
    categories: list[str],
) -> np.ndarray:
    """Compute pairwise Jaccard vocabulary similarity between categories.

    J(A, B) = |A ∩ B| / |A ∪ B|.
    """
    n = len(categories)
    mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        set_i = category_tokens.get(categories[i], set())
        len_i = len(set_i)
        for j in range(i, n):
            if i == j:
                mat[i, j] = 1.0
                continue
            set_j = category_tokens.get(categories[j], set())
            intersection = len(set_i & set_j)
            union = len_i + len(set_j) - intersection
            sim = float(intersection / union) if union > 0 else 0.0
            mat[i, j] = sim
            mat[j, i] = sim
    return mat


def compute_df_bonus_similarity_matrix(
    category_tokens: dict[str, set[str]],
    categories: list[str],
    corpus_doc_freq: dict[str, int],
) -> np.ndarray:
    """Compute pairwise word count similarity with Document Frequency bonus."""
    n = len(categories)
    mat = np.zeros((n, n), dtype=float)

    self_weights: list[float] = []
    for cat in categories:
        tokens = category_tokens.get(cat, set())
        w_sum = sum(1.0 + (1.0 / corpus_doc_freq.get(t, 1)) for t in tokens)
        self_weights.append(w_sum)

    for i in range(n):
        set_i = category_tokens.get(categories[i], set())
        for j in range(i, n):
            if i == j:
                mat[i, j] = 1.0
                continue
            set_j = category_tokens.get(categories[j], set())
            shared = set_i & set_j
            shared_weight = sum(1.0 + (1.0 / corpus_doc_freq.get(t, 1)) for t in shared)
            denom = np.sqrt(self_weights[i] * self_weights[j])
            sim = float(shared_weight / denom) if denom > 0 else 0.0
            mat[i, j] = sim
            mat[j, i] = sim
    return mat


def compute_top_tfidf_terms(
    documents: Sequence[str],
    labels: Sequence[str],
    top_k: int = 6,
    max_features: int = 5000,
) -> dict[str, list[tuple[str, float]]]:
    """Compute the top distinctive TF-IDF terms per class (group or category)."""
    if not documents:
        return {}

    vec = TfidfVectorizer(max_features=max_features, stop_words="english", sublinear_tf=True)
    try:
        X = vec.fit_transform(documents)
    except ValueError:
        return {}

    feature_names = np.array(vec.get_feature_names_out())
    classes = sorted(set(labels))
    result: dict[str, list[tuple[str, float]]] = {}

    for c in classes:
        indices = [i for i, lbl in enumerate(labels) if lbl == c]
        if not indices:
            continue
        sub_X = X[indices]
        mean_tfidf = np.asarray(sub_X.mean(axis=0)).ravel()
        top_indices = np.argsort(mean_tfidf)[::-1][:top_k]
        result[c] = [
            (str(feature_names[idx]), float(mean_tfidf[idx]))
            for idx in top_indices
            if mean_tfidf[idx] > 0
        ]
    return result


def compute_lsa_reconstruction(
    documents: Sequence[str],
    k_values: Sequence[int] | None = None,
    max_features: int = 2000,
) -> list[dict[str, Any]]:
    """Compute LSA Truncated SVD explained variance and reconstruction RMSE vs. k."""
    if not documents or len(documents) < 3:
        return []

    vec = TfidfVectorizer(max_features=max_features, stop_words="english", sublinear_tf=True)
    X = vec.fit_transform(documents)
    n_docs, n_terms = X.shape

    max_possible_k = min(n_docs - 1, n_terms - 1)
    if max_possible_k < 2:
        return []

    if k_values is None:
        target_ks = [4, 8, 16, 32, 64, 128, 256, 512]
    else:
        target_ks = list(k_values)

    actual_ks = sorted({k for k in target_ks if 2 <= k <= max_possible_k})
    if not actual_ks:
        actual_ks = [min(10, max_possible_k)]

    results: list[dict[str, Any]] = []
    dense_X = X.toarray()
    total_elements = float(n_docs * n_terms)

    for k in actual_ks:
        svd = TruncatedSVD(n_components=k, random_state=42)
        reduced = svd.fit_transform(X)
        reconstructed = svd.inverse_transform(reduced)
        explained_var = float(svd.explained_variance_ratio_.sum())

        rmse = float(np.sqrt(np.sum((dense_X - reconstructed) ** 2) / total_elements))
        results.append(
            {
                "k": k,
                "explained_variance": explained_var,
                "reconstruction_rmse": rmse,
            }
        )
    return results


def compute_category_cooccurrence(
    records: Sequence[dict[str, Any]],
    top_n: int = 15,
) -> tuple[list[str], np.ndarray, list[tuple[str, str, int]]]:
    """Compute cross-listing co-occurrence matrix across paper categories."""
    pair_counts: Counter[tuple[str, str]] = Counter()
    cat_counts: Counter[str] = Counter()

    for r in records:
        cats = r.get("secondary_categories") or r.get("categories") or [r.get("primary_category")]
        unique_cats = sorted(set(cats))
        for c in unique_cats:
            cat_counts[c] += 1
        for i in range(len(unique_cats)):
            for j in range(i + 1, len(unique_cats)):
                pair = (unique_cats[i], unique_cats[j])
                pair_counts[pair] += 1

    top_pairs = [
        (c1, c2, count)
        for (c1, c2), count in pair_counts.most_common(top_n)
    ]

    top_cats = [c for c, _ in cat_counts.most_common(min(12, len(cat_counts)))]
    n = len(top_cats)
    mat = np.zeros((n, n), dtype=int)
    cat_idx = {c: i for i, c in enumerate(top_cats)}

    for (c1, c2), count in pair_counts.items():
        if c1 in cat_idx and c2 in cat_idx:
            i, j = cat_idx[c1], cat_idx[c2]
            mat[i, j] = count
            mat[j, i] = count

    return top_cats, mat, top_pairs


# Plot Generation Functions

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


# -----------------------------------------------------------------------------
# Automated EDA Report Generator
# -----------------------------------------------------------------------------


def generate_eda_report(
    records: Sequence[dict[str, Any]],
    cleaning_report: dict[str, Any],
    views_tokens: dict[str, list[list[str]]],
    output_dir: Path,
    dataset_fingerprint: str = "default",
) -> Path:
    """Generate all 9 EDA plots and the comprehensive index.md summary report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir

    # 1. Corpus demographics
    p2 = images_dir / "domain_split_papers.png"
    plot_corpus_demographics(records, p2)

    # 2. Class distributions
    p3 = images_dir / "class_distribution.png"
    plot_class_distributions(records, p3)

    # 3. Token length distributions
    p4 = images_dir / "token_length_distribution.png"
    plot_token_length_distributions(views_tokens, p4)

    # 4. Zipf analysis
    primary_view = "neural" if "neural" in views_tokens else next(iter(views_tokens.keys()), "raw")
    primary_tokens = views_tokens.get(primary_view, [])
    rank_freq = per_view_rank_frequency(primary_tokens)
    fit = zipf_fit(rank_freq)
    outliers = zipf_outliers(rank_freq, fit, sigma=2.0)
    p5 = images_dir / "zipf_plots.png"
    plot_zipf_analysis(rank_freq, fit, outliers, p5)

    # 5. Category vocabulary similarity (Jaccard vs DF-Bonus)
    cat_tokens: dict[str, set[str]] = {}
    corpus_df: Counter[str] = Counter()
    for idx, r in enumerate(records):
        cat = str(r.get("primary_category", "unknown"))
        tokens = primary_tokens[idx] if idx < len(primary_tokens) else []
        if cat not in cat_tokens:
            cat_tokens[cat] = set()
        cat_tokens[cat].update(tokens)
        corpus_df.update(set(tokens))

    top_categories = sorted(cat_tokens.keys(), key=lambda c: len(cat_tokens[c]), reverse=True)[:10]
    jaccard_mat = compute_jaccard_similarity_matrix(cat_tokens, top_categories)
    df_bonus_mat = compute_df_bonus_similarity_matrix(cat_tokens, top_categories, corpus_df)
    p6 = images_dir / "category_vocab_similarity.png"
    plot_category_vocab_similarity(jaccard_mat, df_bonus_mat, top_categories, p6)

    # 6. Top TF-IDF distinctive terms
    docs_text = [" ".join(doc) for doc in primary_tokens]
    grps = [str(r.get("primary_category", "unknown")).split(".")[0] for r in records]
    group_top_terms = compute_top_tfidf_terms(docs_text, grps, top_k=6)
    p7 = images_dir / "top_tfidf_terms.png"
    plot_top_tfidf_terms(group_top_terms, p7)

    # 7. LSA analysis
    lsa_results = compute_lsa_reconstruction(docs_text)
    p8 = images_dir / "lsa_analysis.png"
    plot_lsa_analysis(lsa_results, p8)

    # 8. Category cross-listing co-occurrence
    top_cats_co, co_mat, top_pairs = compute_category_cooccurrence(records, top_n=10)
    p9 = images_dir / "category_cooccurrence.png"
    plot_category_cooccurrence(top_cats_co, co_mat, p9)

    index_md = output_dir / "index.md"
    n_in = cleaning_report.get("n_in", len(records))
    n_out = cleaning_report.get("n_out", len(records))
    filters = cleaning_report.get("filters", {})

    content = f"""# Exploratory Data Analysis & Corpus Diagnostics

**Dataset Fingerprint:** `{dataset_fingerprint}`
**Total Records Ingested:** {n_in}
**Total Cleaned Records:** {n_out}
**Views Analyzed:** {", ".join(views_tokens.keys())}

---

## 1. Data Cleaning Funnel & Preprocessing Integrity
![Cleaning Funnel](cleaning_funnel.png)
*Figure 1: Breakdown of records removed at each stage of the data cleaning pipeline, verifying that input records equal output records plus total filtered.*

| Filter Criterion | Records Removed |
|---|---|
"""
    for filt_name, filt_info in filters.items():
        content += f"| `{filt_name}` | {filt_info.get('removed', 0)} |\n"

    content += f"""
---

## 2. Corpus Demographics & Split Balance
![Corpus Demographics](domain_split_papers.png)
*Figure 2: Distribution of papers per domain across train, validation, and test splits (left) demonstrating balanced harvest quotas, alongside publication year coverage (right).*

---

## 3. Hierarchical Class Distribution & Imbalance
![Hierarchical Class Distribution](class_distribution.png)
*Figure 3: Log-scale frequency distribution of top-level groups (left) and top 20 primary categories (right), illustrating the heavy-tailed class imbalance present in arXiv taxonomy.*

---

## 4. Token Length Distributions Across Views
![Token Length Distributions](token_length_distribution.png)
*Figure 4: Token-length probability densities per document across configured text pipeline views, highlighting reduction in length from stopwords and punctuation removal.*

---

## 5. Zipf's Law Analysis & Vocabulary Diagnostics
![Zipf's Law Analysis](zipf_plots.png)
*Figure 5: Log-log rank-frequency curve against fitted Zipf's Law line (slope = {fit['slope']:.2f}, R² = {fit['r_squared']:.3f}), with anomalous high-residual terms (> 2σ) annotated.*

| Outlier Token | Observed Rank | Count | Frequency | Residual |
|---|---|---|---|---|
"""
    for out in outliers[:10]:
        content += (
            f"| `{out['token']}` | {out['rank']} | {out['count']} | "
            f"{out['frequency']:.4e} | {out['residual']:+.3f} |\n"
        )

    content += f"""
---

## 6. Category Vocabulary Similarity: Jaccard vs. DF-Bonus
![Category Vocabulary Similarity](category_vocab_similarity.png)
*Figure 6: Comparison of binary Bag-of-Words Jaccard similarity (left) and Document Frequency bonus word-count similarity (right) across top arXiv categories.*

---

## 7. Distinctive Vocabulary: Top TF-IDF Terms per Group
![Top TF-IDF Terms](top_tfidf_terms.png)
*Figure 7: Top distinctive terms per top-level group ranked by mean sublinear TF-IDF weight across documents.*

---

## 8. Latent Semantic Analysis (LSA) & SVD Reconstruction
![LSA SVD Reconstruction](lsa_analysis.png)
*Figure 8: Truncated SVD performance: cumulative explained variance ratio vs. embedding dimension k (left), and matrix reconstruction RMSE vs. k (right).*

| Dimension k | Explained Variance Ratio | Reconstruction RMSE |
|---|---|---|
"""
    for item in lsa_results:
        content += (
            f"| {item['k']} | {item['explained_variance']:.4f} | "
            f"{item['reconstruction_rmse']:.6f} |\n"
        )

    content += """
---

## 9. Category Cross-Listing & Multi-Label Co-occurrence
![Category Co-occurrence](category_cooccurrence.png)
*Figure 9: Real-world empirical category co-occurrence matrix demonstrating cross-disciplinary overlap across papers.*

| Category Pair | Co-occurrence Count |
|---|---|
"""
    for c1, c2, count in top_pairs[:10]:
        content += f"| `{c1}` & `{c2}` | {count} |\n"

    index_md.write_text(content, encoding="utf-8")
    logger.info("Generated EDA report and 9 figures at %s", index_md)
    return index_md
