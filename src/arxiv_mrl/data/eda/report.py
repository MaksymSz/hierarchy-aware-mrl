"""Automated EDA report generator: runs all analyses/plots and writes ``index.md``."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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
from arxiv_mrl.data.eda.similarity import (
    compute_category_cooccurrence,
    compute_df_bonus_similarity_matrix,
    compute_jaccard_similarity_matrix,
    compute_lsa_reconstruction,
    compute_top_tfidf_terms,
)
from arxiv_mrl.data.eda.stats import per_view_rank_frequency, zipf_fit, zipf_outliers

logger = logging.getLogger(__name__)


def _select_primary_tokens(views_tokens: dict[str, list[list[str]]]) -> list[list[str]]:
    """Select the primary token view for vocabulary and Zipf analyses."""
    primary_view = "neural" if "neural" in views_tokens else next(iter(views_tokens.keys()), "raw")
    return views_tokens.get(primary_view, [])


def _run_zipf_analysis(
    primary_tokens: list[list[str]], output_dir: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute Zipf fit and outliers and render the Zipf diagnostic plot."""
    rank_freq = per_view_rank_frequency(primary_tokens)
    fit = zipf_fit(rank_freq)
    outliers = zipf_outliers(rank_freq, fit, sigma=2.0)
    plot_zipf_analysis(rank_freq, fit, outliers, output_dir / "zipf_plots.png")
    return fit, outliers


def _run_vocab_similarity(
    records: Sequence[dict[str, Any]],
    primary_tokens: list[list[str]],
    output_dir: Path,
) -> None:
    """Compute Jaccard and DF-bonus category similarity matrices and plot them."""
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
    plot_category_vocab_similarity(
        jaccard_mat, df_bonus_mat, top_categories, output_dir / "category_vocab_similarity.png"
    )


def _run_tfidf_terms(
    records: Sequence[dict[str, Any]], docs_text: list[str], output_dir: Path
) -> None:
    """Extract and plot top distinctive TF-IDF terms per top-level group."""
    grps = [str(r.get("primary_category", "unknown")).split(".")[0] for r in records]
    group_top_terms = compute_top_tfidf_terms(docs_text, grps, top_k=6)
    plot_top_tfidf_terms(group_top_terms, output_dir / "top_tfidf_terms.png")


def _run_lsa_analysis(docs_text: list[str], output_dir: Path) -> list[dict[str, Any]]:
    """Run LSA SVD reconstruction diagnostics and render the LSA plot."""
    lsa_results = compute_lsa_reconstruction(docs_text)
    plot_lsa_analysis(lsa_results, output_dir / "lsa_analysis.png")
    return lsa_results


def _run_cooccurrence(
    records: Sequence[dict[str, Any]], output_dir: Path
) -> list[tuple[str, str, int]]:
    """Compute category cross-listing co-occurrence and render the heatmap."""
    top_cats_co, co_mat, top_pairs = compute_category_cooccurrence(records, top_n=10)
    plot_category_cooccurrence(top_cats_co, co_mat, output_dir / "category_cooccurrence.png")
    return top_pairs


def _render_eda_markdown(
    *,
    dataset_fingerprint: str,
    records: Sequence[dict[str, Any]],
    cleaning_report: dict[str, Any],
    views_tokens: dict[str, list[list[str]]],
    fit: dict[str, Any],
    outliers: list[dict[str, Any]],
    lsa_results: list[dict[str, Any]],
    top_pairs: list[tuple[str, str, int]],
) -> str:
    """Format the full EDA summary report as markdown."""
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

    content += """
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

    return content


def generate_eda_report(
    records: Sequence[dict[str, Any]],
    cleaning_report: dict[str, Any],
    views_tokens: dict[str, list[list[str]]],
    output_dir: Path,
    dataset_fingerprint: str = "default",
) -> Path:
    """Generate all 9 EDA plots and the comprehensive index.md summary report."""
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_corpus_demographics(records, output_dir / "domain_split_papers.png")
    plot_class_distributions(records, output_dir / "class_distribution.png")
    plot_token_length_distributions(views_tokens, output_dir / "token_length_distribution.png")

    primary_tokens = _select_primary_tokens(views_tokens)
    docs_text = [" ".join(doc) for doc in primary_tokens]

    fit, outliers = _run_zipf_analysis(primary_tokens, output_dir)
    _run_vocab_similarity(records, primary_tokens, output_dir)
    _run_tfidf_terms(records, docs_text, output_dir)
    lsa_results = _run_lsa_analysis(docs_text, output_dir)
    top_pairs = _run_cooccurrence(records, output_dir)

    index_md = output_dir / "index.md"
    content = _render_eda_markdown(
        dataset_fingerprint=dataset_fingerprint,
        records=records,
        cleaning_report=cleaning_report,
        views_tokens=views_tokens,
        fit=fit,
        outliers=outliers,
        lsa_results=lsa_results,
        top_pairs=top_pairs,
    )
    index_md.write_text(content, encoding="utf-8")
    logger.info("Generated EDA report and 9 figures at %s", index_md)
    return index_md
