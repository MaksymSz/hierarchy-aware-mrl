# 05 — Benchmark grid: embedders × widths × classifiers

`arxiv-mrl bench` runs every embedder in `configs/benchmark.yaml` at every width with every
classifier, tunes hyper-parameters on the validation split, scores the test split, and
aggregates the results. It is resumable, shardable and failure-isolated.

```text
bench plan ─▶ bench embed ─▶ bench run-cells ─▶ bench aggregate ─▶ bench significance ─▶ bench report
 plan.json    embeddings/      results/*.jsonl     results.csv/.parquet   significance.md     figures/
              <label>/*.npy    predictions/*.npz   comparison.md
```

All artifacts live in `outputs/benchmark/<run_name>/`. `make bench` runs the whole chain.

## Quick start

```sh
make bench-plan                          # how many cells, which widths are skipped (writes plan.json)
make bench-embed FAMILY=baselines        # TF-IDF/BoW+SVD, Word2Vec, MiniLM; cached per fingerprint
make bench-embed FAMILY=encoders         # friend's checkpoints (skipped with a warning if untrained)
make bench-run                           # or: make bench-run SHARD=0/4 (run 4 shards in parallel)
make bench-aggregate bench-significance bench-report
make bench TUNING=none                   # everything, no hyper-parameter search (fast sanity run)
```

Re-running `bench-run` skips every cell that already has an `ok` record, so an interrupted run
continues where it stopped. Failed cells are retried. `--cell-id <id>` re-runs one cell.

## The grid (`configs/benchmark.yaml`)

| Key | Meaning |
|---|---|
| `embedders` | `name` is `bow_svd`, `tfidf_svd`, `w2v`, `minilm` or `ckpt:<experiment>`. `label` makes one model usable twice (`w2v` with `sg: 1` and `sg: 0`). `view` picks the preprocessed text (`raw`, `neural`, `sparse`, `sparse_ngrams`, …). `params` go to the embedder constructor. |
| `dimensions` | Widths evaluated. Widths above an embedder's native width are skipped and listed in `plan.json` (MiniLM is 384-d). |
| `reductions` | `prefix` (slice the leading d coordinates) and/or `pca` (top-d components of the **train** embeddings). Nested embedders (SVD/LSA, Matryoshka checkpoints) only use `prefix`; others run every reduction, so *naive truncation vs. PCA vs. learned nesting* is in the table. |
| `classifiers` | `logreg`, `knn`, `random_forest`, `xgboost`, `mlp`, `nearest_centroid`, `hier_topdown_logreg`. `params` fixes values, `search` lists values to tune, `max_train_samples` caps the training set (tree models). |
| `tuning` | `method` `none`/`grid`/`random`, `max_trials` per cell (the same for every classifier), `metric`, and a wall-clock `max_cell_minutes`. |
| `seeds` | Seeds change the classifier, the tuning sample and the training subsample. Embeddings are computed once. |

`hier_topdown_logreg` puts the hierarchy in the **classifier**: `p(category) = p(group) ·
p(category | group)`. Comparing it with a hierarchy-aware embedding (friend's models + `logreg`)
answers "where does the hierarchy help more?".

Validation rules: unknown keys, classifiers, embedders or reductions, duplicate labels, and
non-ascending widths are rejected when the config loads.

## Method notes

* Fit on **train only**: embedders, PCA, class weights. Hyper-parameters are chosen on **validation**.
  The test split is used for scoring only, once per cell.
* Rows are L2-normalized after reduction. Classifiers train on rows that have a category label
  (rare categories dropped by preprocessing have none) and are scored on labeled test rows.
* Every classifier returns probabilities over the full category list, so top-3 and group metrics
  are comparable. A category absent from the training rows simply never wins.
* `class_weighting: balanced` passes `n / (k · n_c)` sample weights to classifiers that accept
  them (logreg, forest, xgboost, hierarchical); kNN, MLP and centroids ignore them.

## What is recorded per cell

`val_score`, `test_macro_f1`, `test_accuracy` (= micro-F1), `test_balanced_accuracy`,
`test_top3_accuracy`, `test_group_accuracy`, the chosen `best_params`, number of trials,
`tune_seconds`, `predict_seconds`, `bytes_per_paper`, embedding latency, and the test predictions
(`predictions/<cell_id>.npz`, for later McNemar/bootstrap tests). Cosine retrieval
(precision@k, recall@k, MRR) is computed once per embedder, reduction and width.

`comparison.md` contains: top configurations, the classifier chosen **on validation** per
embedder/width (the fair headline table), macro-F1 by width per classifier, Matryoshka retention
(`F1(d) / F1(widest)`), the smallest width keeping 95% of full-width F1, classifier dependence
(best − worst across classifiers), retrieval, and failed cells. `significance.md` is a Friedman
test with Nemenyi critical difference over (width, classifier, seed) blocks.

## Parallel runs and Airflow

`bench run-cells --shard i/n` takes whole (embedder, reduction) groups, so each shard loads each
embedding once and writes its own `results/cells-i-of-n.jsonl`; shards can run concurrently with no
coordination. The `arxiv_embedding_benchmark` DAG runs `plan_grid → embed_baselines /
embed_encoders → evaluate_grid → aggregate_results → statistical_significance → generate_report`.
Its `tuning` parameter overrides `tuning.method`.

## Adding things

* **Classifier:** write a builder in `benchmark/classifiers.py` returning an object with
  `fit(x, y, sample_weight=None)` and `predict_proba(x)` over `ctx.num_classes`, register it in
  `CLASSIFIERS`, then list it in the YAML. `FullProbaClassifier` adapts any scikit-learn estimator.
* **Embedder:** add it to `embeddings/registry.py` (`EMBEDDERS`) and, if its leading coordinates
  are ordered by importance, to `NESTED_BY_DEFAULT` in `benchmark/config.py`.

## Not covered yet

Custom metrics from the plan (E4: taxonomy-weighted accuracy, cross-list accuracy, HACE, taxonomy
alignment), hierarchical precision/recall, paired bootstrap CIs and McNemar tests. The saved
predictions are the input for those.
