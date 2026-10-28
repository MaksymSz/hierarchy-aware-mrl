# 04 — Custom metrics

Computed by `arxiv-mrl bench metrics` after a benchmark run. All of them are derived from
saved artifacts: nothing is refit, and the test split is only read, never tuned on.

Notation: `y` is the true primary category, `ŷ` the prediction, `d(a, b)` the number of edges
between two taxonomy nodes (nodes in different groups are joined through a virtual root),
`D = max d` over the label space, `M(w)` a metric at embedding width `w`.

| Metric | Formula | Read it as |
|---|---|---|
| **TWA** taxonomy-weighted accuracy | `1 − mean d(y, ŷ) / D` | Accuracy with partial credit. Always `>= accuracy`. At equal accuracy, the higher TWA makes milder errors (`cs.LG` vs `stat.ML`, not `hep-th`). |
| **CLA** cross-list-aware accuracy | `mean[ŷ ∈ {primary} ∪ cross-listed]` | Counts any category the authors listed as correct. `ambiguity_gap = CLA − accuracy` is the share of "errors" that are defensible labels. |
| **Retention** `R(w)` | `M(w) / M(w_max)` | How much quality is left at width `w`. |
| **AURC** | area under `R` over `log2 w`, divided by `log2 w_max − log2 w_min` | 1.0: the narrowest prefix already keeps everything. Near 0: quality only appears at full width. |
| **d95** | smallest `w` with `R(w) >= 0.95` | The width you need to keep 95% of full-width quality. Empty when never reached. |
| **HACE** | `AURC(TWA) × TWA(w_max)` | One number that is high only if the embedding is good, stays good under compression, and errs mildly. Headline metric; always read it with `aurc_twa` and `twa_max` next to it. |
| **TAS** taxonomy alignment | Spearman rho between pairwise cosine distances of train class centroids and the taxonomy distances of the same category pairs | Positive: the geometry mirrors the hierarchy. Per width, so it shows whether the structure survives compression. Classifier-free. |
| **silhouette_group / silhouette_category** | cosine silhouette of train rows (<= 4000 sampled, seeded) with group / category labels | Group above category means coarse structure is clearer than fine structure. |
| **CDI** classifier dependence index | `(max_c M − min_c M) / max_c M` over classifiers | Near 0: the embedding does the work and the classifier barely matters. |
| **linear_probe_gap** | `max(M(mlp), M(xgboost), M(random_forest)) − M(logreg)` | Positive: information is present but not linearly accessible (typical for small prefixes). |
| **Pareto flag** | no other row is both smaller (`bytes_per_paper`) and better (macro-F1) | The efficient frontier of quality against storage. |

## Output files (`outputs/benchmark/<run>/`)

* `custom_cells.csv`: TWA, CLA, `ambiguity_gap` and mean tree distance per cell.
* `custom_summary.csv`: means over seeds per (embedder, reduction, classifier, width) with the
  Pareto flag.
* `custom_curves.csv`: AURC, d95 (for macro-F1 and TWA) and HACE per (embedder, reduction,
  classifier).
* `custom_cdi.csv`: CDI and linear-probe gap per (embedder, reduction, width).
* `custom_alignment.csv`: TAS and silhouettes per (embedder, reduction, width).
* `custom_metrics.md`: the leaderboard and the tables above in one page.

## Caveats

* Distances use the label space actually used (after the rare-class policy). Categories missing
  from the taxonomy artifact are treated as maximally far from everything.
* CLA matches cross-listed categories by exact name against the label space; cross-lists that
  were merged or dropped by preprocessing cannot be credited.
* Retention divides by the widest width, so it measures loss relative to this run's own maximum,
  not to an absolute ceiling. Compare AURC only between runs with the same width grid.
* HACE and AURC are computed on means over seeds. With a single seed they carry no uncertainty;
  use `bench significance` and several seeds before ranking close results.
* Not implemented yet: temporal drift (needs a random-split protocol), per-year accuracy.
