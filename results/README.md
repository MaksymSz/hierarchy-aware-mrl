# Benchmark results

Embedding models × classifiers × vector widths, on the arXiv primary-category task.

## Setup

- **Corpus:** 28,609 papers (23,003 train / 2,865 val / 2,741 test), 147 categories, chronological split.
  Test macro-F1 is computed over the 134 categories present in the test split.
- **Embedders:** BoW-SVD, TF-IDF-SVD, Word2Vec (skip-gram, CBOW), MiniLM, gte-base,
  all-mpnet-base-v2, and two custom encoders trained by a collaborator (`ckpt_baseline`,
  `ckpt_hierarchy_mrl`).
- **Widths:** 32, 64, 128, 256, 384, 512, 768 (widths above an embedder's native size are skipped).
- **Reductions:** `prefix` (first d dimensions) and `pca` (fitted on train). Nested embedders use `prefix` only.
- **Classifiers:** logreg, kNN, nearest centroid, hierarchical top-down logreg, random forest, MLP.
- **Seeds:** 0, 1, 2. Hyper-parameters are tuned on the validation split only.


## Main files

| File | One row is | Use it for |
| --- | --- | --- |
| `results_mean_over_seeds.csv` | embedder × reduction × classifier × width, averaged over seeds (552 rows) | tables and plots in the report |
| `results_per_seed.csv` | one cell, i.e. one seed (1,656 rows) | significance tests, hyper-parameters (`best_params`), timings, single cells |
| `COMPARISON.md` | | ready-made tables: top configurations, macro-F1 by width and classifier, retention, d95, retrieval |
| `SIGNIFICANCE.md`, `significance.json` | | Friedman + Nemenyi tests, for embedders and for classifiers |

Main metrics: `test_macro_f1` (headline), `test_accuracy`, `test_top3_accuracy`,
`test_group_accuracy` (correct arXiv group), `test_balanced_accuracy`, `val_score`,
`bytes_per_paper`, `embed_latency_us_per_paper`.

## `additional_metrics/`

Computed after the run from saved predictions and embeddings.

| File | One row is | Columns | Meaning |
| --- | --- | --- | --- |
| `compression_curves.csv` | embedder × reduction × classifier | `f1_max`, `twa_max`, `aurc_f1`, `d95_f1`, `aurc_twa`, `d95_twa`, `hace` | How quality holds up as the width shrinks. `aurc`: area under retention over log2(width), near 1 means the narrowest width already keeps almost everything. `d95`: smallest width keeping 95% of full-width quality (empty if never reached). |
| `classifier_dependence.csv` | embedder × reduction × width | `best`, `worst`, `cdi`, `linear_probe_gap` | `cdi = (best - worst) / best` across classifiers; near 0 means the classifier barely matters. `linear_probe_gap`: best of MLP / random forest minus logreg; positive means information is present but not linearly accessible. |
| `taxonomy_metrics_mean_over_seeds.csv` | embedder × reduction × classifier × width | `test_macro_f1`, `twa`, `twa_skill`, `cla`, `ambiguity_gap`, `bytes_per_paper`, `pareto_f1_vs_bytes` | Taxonomy-aware errors and storage cost (see below). |
| `taxonomy_metrics_per_seed.csv` | one cell | `twa`, `twa_skill`, `cla`, `ambiguity_gap`, `mean_tree_distance` | Same, before averaging over seeds. |
| `taxonomy_alignment.csv` | embedder × reduction × width | `tas_spearman`, `silhouette_group`, `silhouette_category` | Whether the embedding geometry mirrors the arXiv hierarchy. |

Definitions:

- **TWA**: accuracy with partial credit for near misses in the taxonomy; always at least accuracy.
  `twa_skill` rescales it so chance is 0 and exact is 1.
- **CLA**: accuracy that also accepts any cross-listed category as correct.
  `ambiguity_gap = cla - accuracy` is the share of errors that are defensible labels.
- **HACE**: `aurc_twa × twa_max`. High only if the embedding is good, robust to compression and errs mildly.
- **TAS**: Spearman correlation between embedding distances of class centroids and taxonomy distances.
- **Pareto flag**: no other row is both smaller (`bytes_per_paper`) and better in macro-F1.

Full definitions are in `docs/04-metrics.md`.
