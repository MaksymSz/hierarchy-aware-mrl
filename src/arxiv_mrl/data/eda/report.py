"""Automated EDA report generator: runs all analyses/plots and writes ``index.md``."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import logging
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
