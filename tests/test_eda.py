"""Unit tests for EDA, vocabulary statistics, Zipf analysis, and automated reports."""

import json
from pathlib import Path
from typing import Any

import pytest

from arxiv_mrl.data.eda import (
    compute_category_cooccurrence,
    compute_df_bonus_similarity_matrix,
    compute_jaccard_similarity_matrix,
    compute_lsa_reconstruction,
    compute_top_tfidf_terms,
    generate_eda_report,
    oov_rate,
    per_view_rank_frequency,
    type_token_ratio,
    vocab_vs_min_df,
    zipf_fit,
    zipf_outliers,
)


def test_per_view_rank_frequency_empty() -> None:
    assert per_view_rank_frequency([]) == []
    assert per_view_rank_frequency([[]]) == []


def test_per_view_rank_frequency_basic() -> None:
    docs = [
        ["the", "model", "learns", "the", "representation"],
        ["the", "paper", "presents", "a", "model"],
    ]
    rf = per_view_rank_frequency(docs)
    assert len(rf) > 0
    # "the" appears 3 times, should be rank 1
    assert rf[0]["token"] == "the"
    assert rf[0]["rank"] == 1
    assert rf[0]["count"] == 3
    total = sum(len(d) for d in docs)
    assert rf[0]["frequency"] == pytest.approx(3 / total)
    # "model" appears 2 times, should be rank 2
    assert rf[1]["token"] == "model"
    assert rf[1]["rank"] == 2
    assert rf[1]["count"] == 2


def test_zipf_fit_synthetic() -> None:
    # Synthetic Zipfian distribution: count = int(10000 / rank)
    ranks = list(range(1, 101))
    counts = [int(10000 / r) for r in ranks]
    total = sum(counts)
    rank_freq = [
        {"rank": r, "token": f"word_{r}", "count": c, "frequency": c / total}
        for r, c in zip(ranks, counts, strict=False)
    ]
    fit = zipf_fit(rank_freq)
    assert fit["slope"] == pytest.approx(-1.0, abs=0.15)
    assert fit["r_squared"] > 0.95
    assert fit["std_residual"] > 0


def test_zipf_fit_edge_cases() -> None:
    assert zipf_fit([])["r_squared"] == 0.0
    assert zipf_fit([{"rank": 1, "token": "a", "count": 1, "frequency": 1.0}])["r_squared"] == 0.0


def test_zipf_outliers_detection() -> None:
    ranks = list(range(1, 101))
    counts = [int(10000 / r) for r in ranks]
    counts[79] = 5000
    total = sum(counts)
    rank_freq = [
        {"rank": r, "token": f"word_{r}", "count": c, "frequency": c / total}
        for r, c in zip(ranks, counts, strict=False)
    ]
    fit = zipf_fit(rank_freq)
    outliers = zipf_outliers(rank_freq, fit, sigma=2.0)
    assert len(outliers) >= 1
    outlier_tokens = [o["token"] for o in outliers]
    assert "word_80" in outlier_tokens


def test_vocab_vs_min_df() -> None:
    docs = [
        ["deep", "learning", "model"],
        ["deep", "neural", "network"],
        ["deep", "learning", "network"],
    ]
    cutoffs = [1, 2, 3, 4]
    sizes = vocab_vs_min_df(docs, cutoffs)
    assert sizes[1] == 5
    assert sizes[2] == 3
    assert sizes[3] == 1
    assert sizes[4] == 0


def test_type_token_ratio() -> None:
    assert type_token_ratio([]) == 0.0
    docs = [["a", "b", "c"], ["a", "d"]]
    assert type_token_ratio(docs) == pytest.approx(0.8)


def test_oov_rate() -> None:
    assert oov_rate([], {"a", "b"}) == 0.0
    train_vocab = {"neural", "network", "learning"}
    eval_docs = [["neural", "model"], ["deep", "learning"]]
    assert oov_rate(eval_docs, train_vocab) == pytest.approx(0.5)


def test_similarity_matrices() -> None:
    cat_tokens = {
        "cs.LG": {"neural", "network", "loss", "gradient", "model"},
        "cs.AI": {"agent", "search", "model", "network"},
        "math.PR": {"martingale", "measure", "probability"},
    }
    categories = ["cs.LG", "cs.AI", "math.PR"]
    jaccard_mat = compute_jaccard_similarity_matrix(cat_tokens, categories)
    assert jaccard_mat.shape == (3, 3)
    for i in range(3):
        assert jaccard_mat[i, i] == pytest.approx(1.0)
    assert jaccard_mat[0, 1] == pytest.approx(jaccard_mat[1, 0])
    assert jaccard_mat[0, 2] == pytest.approx(0.0)

    corpus_df = {"model": 2, "network": 2, "neural": 1, "loss": 1, "martingale": 1}
    df_mat = compute_df_bonus_similarity_matrix(cat_tokens, categories, corpus_df)
    assert df_mat.shape == (3, 3)
    for i in range(3):
        assert df_mat[i, i] == pytest.approx(1.0)
    assert df_mat[0, 2] == pytest.approx(0.0)
    assert df_mat[0, 1] > 0.0


def test_top_tfidf_terms() -> None:
    docs = [
        "deep neural networks learning gradients",
        "convolutional neural networks computer vision image",
        "quantum entanglement states qubits hamiltonian",
        "quantum spin hall effect topological insulators",
    ]
    labels = ["cs", "cs", "physics", "physics"]
    top_terms = compute_top_tfidf_terms(docs, labels, top_k=3)
    assert "cs" in top_terms
    assert "physics" in top_terms
    physics_words = [t[0] for t in top_terms["physics"]]
    assert any(w in physics_words for w in ("quantum", "qubits", "hamiltonian", "topological"))


def test_lsa_reconstruction() -> None:
    docs = [
        "neural network optimization gradient descent algorithm",
        "deep learning convolutional vision transformer model",
        "quantum computing qubit state superconduction algorithm",
        "statistical mechanics phase transition lattice spin model",
        "portfolio optimization risk return financial asset pricing",
    ]
    results = compute_lsa_reconstruction(docs, k_values=[2, 3])
    assert len(results) == 2
    # Explained variance should increase with k
    assert results[1]["explained_variance"] >= results[0]["explained_variance"]
    # RMSE should decrease with k
    assert results[1]["reconstruction_rmse"] <= results[0]["reconstruction_rmse"]


def test_category_cooccurrence() -> None:
    records = [
        {"categories": ["cs.LG", "stat.ML", "math.ST"]},
        {"categories": ["cs.LG", "stat.ML"]},
        {"categories": ["cs.CV", "cs.LG"]},
        {"categories": ["math.PR"]},
    ]
    top_cats, mat, top_pairs = compute_category_cooccurrence(records, top_n=5)
    assert len(top_cats) > 0
    # ("cs.LG", "stat.ML") appears twice
    pairs_dict = {(p[0], p[1]): p[2] for p in top_pairs}
    pairs_dict.update({(p[1], p[0]): p[2] for p in top_pairs})
    assert pairs_dict.get(("cs.LG", "stat.ML"), 0) == 2
