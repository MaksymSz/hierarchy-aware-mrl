"""Category similarity, distinctive-term, and structure analyses.

Jaccard / DF-bonus vocabulary similarity, TF-IDF distinctive terms, LSA/SVD
reconstruction, and category cross-listing co-occurrence.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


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
