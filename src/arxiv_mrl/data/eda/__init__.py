"""Exploratory data analysis, vocabulary statistics, and Zipf's law analysis.

Submodules:
* :mod:`.stats` — rank-frequency, Zipf fit/outliers, vocab-vs-min_df, TTR, OOV rate.
* :mod:`.similarity` — Jaccard/DF-bonus category similarity, TF-IDF terms, LSA, co-occurrence.
* :mod:`.plots` — matplotlib plot-generation functions.
* :mod:`.report` — ``generate_eda_report()`` orchestrator, used by the CLI.
"""

from __future__ import annotations

from arxiv_mrl.data.eda.plots import (
    plot_category_cooccurrence,
    plot_category_vocab_similarity,
    plot_class_distributions,
    plot_corpus_demographics,
    plot_lsa_analysis,
    plot_token_length_distributions,
    plot_top_tfidf_terms,
    plot_zipf_analysis,
)
from arxiv_mrl.data.eda.report import generate_eda_report
from arxiv_mrl.data.eda.similarity import (
    compute_category_cooccurrence,
    compute_df_bonus_similarity_matrix,
    compute_jaccard_similarity_matrix,
    compute_lsa_reconstruction,
    compute_top_tfidf_terms,
)
from arxiv_mrl.data.eda.stats import (
    oov_rate,
    per_view_rank_frequency,
    type_token_ratio,
    vocab_vs_min_df,
    zipf_fit,
    zipf_outliers,
)

__all__ = [
    "compute_category_cooccurrence",
    "compute_df_bonus_similarity_matrix",
    "compute_jaccard_similarity_matrix",
    "compute_lsa_reconstruction",
    "compute_top_tfidf_terms",
    "generate_eda_report",
    "oov_rate",
    "per_view_rank_frequency",
    "plot_category_cooccurrence",
    "plot_category_vocab_similarity",
    "plot_class_distributions",
    "plot_corpus_demographics",
    "plot_lsa_analysis",
    "plot_token_length_distributions",
    "plot_top_tfidf_terms",
    "plot_zipf_analysis",
    "type_token_ratio",
    "vocab_vs_min_df",
    "zipf_fit",
    "zipf_outliers",
]
