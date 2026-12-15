# Hierarchical arXiv classification with Matryoshka representations

A master's Advanced Data Mining project: classify scientific papers into their arXiv
primary category from title and abstract, using a text encoder trained from scratch.

```text
title + abstract → tokenizer → BiGRU + attention encoder → 512-d embedding
                 → Matryoshka prefixes (32 … 512) → linear heads → group / archive / category
```

The research question is whether **hierarchy-aware Matryoshka representation learning (MRL)**
gives compact embeddings that keep classification accuracy and reflect the arXiv taxonomy,
compared with standard MRL, fixed-width encoders and text baselines.

No pretrained language model is used for the core encoders. Pretrained sentence encoders
(MiniLM, gte-base, all-mpnet-base-v2) appear only as baselines in the benchmark.

**Status.** The data pipeline, the encoder training code (including contrastive pre-training),
the evaluation metrics and the embedding benchmark are implemented. The full benchmark has been
run through Airflow on a 28,609-paper corpus (23,003 train / 2,865 val / 2,741 test, 147
categories) with encoders trained by a collaborator. The trained encoders are far behind
the pretrained baselines; see [Results so far](#results-so-far). A 150k–250k corpus has not been
harvested.

For a full written reference (every module, metric and data step), see the project dictionary
in `.private/project-dictionary.md` (not committed).

## Setup

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/getting-started/installation/) and GNU Make.
Airflow is developed for Linux and WSL2 and has also been run on macOS (Apple silicon).

```sh
make setup      # uv sync --locked with the dev, bench, tracking and quality groups
make check      # ruff lint, mypy, pytest
```

Other useful targets: `make format` (ruff autofix), `make lock` (re-resolve `uv.lock`, deliberate
only), `make build` (wheel and sdist in `dist/`), `make smoke` (validates all four experiment configs).

Dependency groups (`pyproject.toml`):

| Group | Contents |
| --- | --- |
| core | torch, pytorch-lightning, torchmetrics, numpy, pandas, PyYAML, tqdm, nltk |
| `dev` | pytest, ruff, mypy and type stubs |
| `bench` | scikit-learn, scipy, gensim, sentence-transformers, pyarrow, optuna, matplotlib, seaborn, umap-learn, scikit-posthocs, xgboost |
| `tracking` | mlflow |
| `quality` | pandera |
| `workflow` | Airflow 3.1.8 (installed separately, see below) |

The `tracking` and `workflow` groups conflict and must not be installed into the same environment.

## Quick start

The stages run in this order. Each one reads the output of the previous one.

```sh
make collect-all TARGET_PAPERS=5000     # harvest per domain (cs, math, physics by default), then merge
make preprocess                          # clean, dedup, split, vocabulary, labels, views, tensors
uv run arxiv-mrl validate-data --stage processed   # quality gate (leakage, split ratios, taxonomy, funnel)
uv run arxiv-mrl eda                                  # exploratory report and figures
make pretrain EXPERIMENT=mrl             # optional: self-supervised contrastive pre-training
make train EXPERIMENT=mrl                # supervised training (INIT_FROM=<ckpt> to fine-tune)
make evaluate EXPERIMENT=mrl             # metrics, plots and embeddings for the newest run
make bench                               # embedder × width × classifier benchmark (see below)
```

`make pipeline` runs collect, preprocess, train and evaluate for one experiment.

Stage commands call one shared CLI, `arxiv-mrl`, which the Makefile, the scripts and the
Airflow DAGs all use:

```sh
uv run arxiv-mrl <stage> --experiment <name> [--root PATH] [--validate-only] ...
```

Stages: `validate`, `collect`, `merge`, `preprocess`, `validate-data`, `eda`, `pretrain`, `train`,
`evaluate`, `bench`. Run `uv run arxiv-mrl --help` for the full flags.

## Experiments

Each experiment is one YAML file in `configs/experiments/`. Shared settings are in `configs/*.yaml`.
Unknown keys and invalid values are rejected when the config loads.

| Experiment | Representation | Heads | Hierarchy term |
| --- | --- | --- | --- |
| `baseline` | fixed 512-d | category | no |
| `mrl` | Matryoshka 32/64/128/256/512 | category at each width | no |
| `hierarchical` | fixed 512-d | group, archive, category | yes |
| `hierarchy_mrl` | Matryoshka 32/64/128/256/512 | group, archive, category at each width | yes (proposed method) |

Loss: per width and per level, cross-entropy weighted by `loss_weights`; for hierarchy-aware
experiments, a KL term that aligns the category distribution, projected onto groups, with the group
head (weight 0.1). Widths are combined with `dimension_weights`. Labels that a paper does not have
(for example an archive) are masked out, not turned into fake classes.

Initial loss and dimension weights are research settings. They have not been tuned.

## Data

- **Source:** arXiv metadata over OAI-PMH (`https://oaipmh.arxiv.org/oai`). Bulk harvesting only.
  The collector is resumable, rate-limited and keeps a page cache. See
  [arXiv bulk data](https://info.arxiv.org/help/bulk_data.html).
- **Domains:** `cs`, `math`, `physics`, `stat`, `eess`, `q-bio`, `q-fin`, `econ` (`configs/data.yaml`).
- **Date window:** papers submitted 2019-01-01 to 2024-12-31. Per-category cap 3000.
- **Cleaning:** NFKC normalization, HTML unescaping, LaTeX placeholders, placeholders for URLs,
  emails, IDs and numbers, and filters for empty, withdrawn, too short or too long, and non-English
  abstracts. Every filter is counted in `cleaning_report.json`.
- **Categories:** aliases resolved, legacy codes mapped, bare archives handled, categories with
  fewer than 50 training papers merged into their parent. Categories unseen in training are reported,
  not silently dropped.
- **Taxonomy:** `data/interim/taxonomy.json` (source: arXiv category taxonomy, versioned, 161 nodes:
  8 groups, 4 archives, categories). Parent links are explicit.
- **Splits:** deduplicated by canonical ID and by text hash. Split per domain, chronologically,
  80/10/10, keeping papers with the same date on the same side of a cut. A stratified random split is
  stored alongside for comparison.
- **Vocabulary and label maps** are fitted on the training split only.
- **Text views:** `raw`, `neural`, `sparse`, `sparse_stem`, `sparse_ngrams` (`configs/preprocessing.yaml`).
  Stateful steps (domain stopwords, phrases) are fitted on the training split only.

Processed artifacts live in `data/processed/` (manifest, label maps, vocabulary, views, a tensor cache
under `tensors/<split>/`). Each derived stage writes a `meta.json` with a content fingerprint, so
caches are reused only when their inputs and config are unchanged.

## Benchmark

`make bench` (or the individual `bench-*` targets) runs every embedder in `configs/benchmark.yaml` at
every width, with every classifier and seed, and writes comparison tables, significance tests and figures.

```sh
make bench-plan                        # cell count and skipped widths; writes plan.json
make bench-embed FAMILY=baselines      # BoW/TF-IDF + SVD, Word2Vec, pretrained sentence encoders
make bench-embed FAMILY=encoders       # trained checkpoints (skipped if none exist yet)
make bench-run SHARD=0/4               # resumable; run shards in parallel
make bench-metrics                     # custom research metrics (see below)
make bench-aggregate bench-significance bench-report
```

- **Embedders:** BoW-SVD, TF-IDF-SVD, Word2Vec (skip-gram and CBOW), MiniLM, gte-base and
  all-mpnet-base-v2 (pretrained, no fine-tuning; the last two are 768-d), and trained encoders
  (`ckpt:<experiment>`). Any sentence-transformers model can be added as
  `{name: minilm, label: <label>, view: raw, params: {model_name: <hf id>}}`.
- **Widths:** `dimensions` in the config (default 32 to 768). Widths above an embedder's native size
  are skipped. The planner assumes 512 until embeddings exist, so its cell count can be slightly low
  for 768-d models.
- **Reductions:** `prefix` and `pca` (PCA fitted on train). Nested embedders use `prefix` only.
  PCA is clearly better than prefix for non-nested models.
- **Classifiers:** logistic regression, kNN (cosine), nearest centroid, hierarchical top-down logistic
  regression, random forest (capped to 50k training rows), MLP. XGBoost is supported but off by default
  because it dominates the runtime.
- **Seeds:** vary the classifier and sampler only, not the embedding. Deterministic classifiers (logreg,
  kNN, nearest centroid, hierarchical logreg) return identical scores for every seed.
- **Tuning:** validation split only, a fixed trial budget per cell (`tuning.method: random`), and the
  test split is never used for selection.
- **Outputs** (`outputs/<run_id>/benchmark/`; the run id is the Airflow `run_id` parameter or a
  timestamp): `results.csv` and `results.parquet` (one row per cell), saved predictions, embeddings,
  `comparison.md`, `significance.md`, `custom_metrics.md` plus `custom_*.csv`, and `figures/`. Each cell
  is also logged to MLflow (`mlflow_experiment`).
- **Significance:** Friedman test with Nemenyi post-hoc, once with embedders as the compared models
  (blocks: width × classifier × seed) and once with classifiers (blocks: embedder × reduction × width,
  seeds averaged to avoid counting identical deterministic runs repeatedly). The embedder test still
  uses seeds as blocks, so its p-value is overstated; read the ranking, not the p-value.

### Plugging in externally trained encoders

A trained run is picked up as `ckpt:<experiment>` when
`outputs/<experiment>/<run>/results/fit_summary.json` exists and its `best_checkpoint` path
(relative to the run) points to a `.ckpt` file. Copy the run folder (`checkpoints/`, `results/`,
`config.yaml`) into `outputs/`, then list `- {name: "ckpt:<experiment>"}` under `embedders`.

- If the checkpoint was trained on a different vocabulary, tokens are remapped to the current
  vocabulary by word; unseen words become `<unk>`. The overlap is recorded in the embedding's
  `meta.json` (`token_remap`). Scores for such models are understated.
- Encoders are embedded through `scripts/bench_embed.py` (the DAG and `make bench-embed` use it).
  It imports torch before the package, because importing xgboost first (done in
  `arxiv_mrl/__init__.py`) makes loading a Lightning checkpoint segfault on macOS.

Custom metrics, defined in `docs/04-metrics.md`:

- **TWA**: accuracy with partial credit for near misses in the taxonomy.
- **CLA**: accuracy that counts cross-listed categories as correct. Its gap to plain accuracy shows
  how many "errors" are defensible labels.
- **Retention, AURC, d95**: how much quality survives compression to smaller widths.
- **HACE**: the headline score, combining TWA, its compression robustness and its full-width value.
- **TAS**: whether the embedding geometry mirrors the taxonomy.
- **CDI and linear-probe gap**: how much the classifier choice matters.

Details, caveats and config keys are in `docs/05-benchmark.md`.

## Results so far

Full benchmark, 1,764 cells, test macro-F1, best over widths, classifiers and seeds
(`results/20261215-benchmark`):

| Embedder | Best | Note |
| --- | --- | --- |
| gte-base | 0.476 | prefix at 768-d; with PCA 0.449 already at 128-d |
| all-mpnet-base-v2 | 0.473 | PCA |
| MiniLM | 0.438 | |
| TF-IDF-SVD / Word2Vec skip-gram | 0.384 / 0.377 | |
| trained `baseline` / `hierarchy_mrl` | 0.295 / 0.294 | on par with Word2Vec CBOW and BoW |
| trained `mrl` | 0.157 | trained on a 2.3k-paper sample, not comparable |

- Pretrained encoders with PCA are significantly better than all trained encoders.
- The learned nesting works: `hierarchy_mrl` keeps about 96% of its macro-F1 at 32 dimensions, while
  prefix-truncated gte-base keeps about 52%. The absolute level of the trained encoders is low.
- Classifiers: logreg, MLP and hierarchical logreg form a top group; kNN, nearest centroid and random
  forest form a bottom group. logreg is not significantly better than MLP. Hierarchical logreg does not
  beat plain logreg on macro-F1.
- Trained encoders reproduce the collaborator's own test numbers (macro-F1 about 0.29 to 0.30).

## Airflow

Four DAGs, connected by Airflow assets. Set up on Linux, WSL2 or macOS:

```sh
make workflow-install        # separate .airflow-venv with Airflow 3.1.8
make airflow-check           # DAG import and structure tests
make airflow                 # local standalone server
make airflow-trigger EXPERIMENT=hierarchy_mrl
make airflow-trigger-full                 # all three stages in order
make airflow-trigger-full STAGES="data benchmark"   # a subset
```

To run only the benchmark, trigger `arxiv_embedding_benchmark` with
`{"run_id": "<name>", "config": "configs/benchmark.yaml"}`. Results go to `outputs/<name>/benchmark/`.
`make stop` stops Airflow, MLflow and the project's background processes. On a laptop, keep it awake
(lid open or `caffeinate`); a sleeping machine pauses the run, and `evaluate_grid` resumes from the
finished cells.

| DAG | Role |
| --- | --- |
| `arxiv_data_pipeline` | Harvest per domain, merge, validate, preprocess, EDA. Emits `arxiv://processed_dataset`. |
| `arxiv_encoder_training` | Trains the four experiments. Runs on the processed-dataset asset. Emits `arxiv://encoder_checkpoints`. |
| `arxiv_embedding_benchmark` | Benchmark grid, custom metrics, aggregation, significance, report. Runs on the checkpoints asset or by manual trigger. Baseline and encoder embedding run in parallel. |
| `arxiv_full_pipeline` | Manual. Runs the three DAGs above in order and waits for each. |

Each DAG also runs on its own. `arxiv_full_pipeline` passes `emit_asset=false` to the first two so a
stage does not start the next one twice.

## Artifacts and reproducibility

- Seeds are set for Python, NumPy, PyTorch and data-loader workers. Training and benchmark settings
  are in YAML and are copied into each run directory.
- Run directories for training are `outputs/<experiment>/<timestamp>-<suffix>/` and are never
  overwritten.
- Derived data is keyed by content fingerprint (`data/fingerprint.py`).
- Results are not comparable across different manifests, taxonomy versions or seeds. Record those
  alongside any result.

  
## Repository layout

```text
configs/               data, preprocessing, model, training, pretrain, evaluation, benchmark YAML
configs/experiments/   the four experiment definitions
dags/                  Airflow DAGs
data/{raw,interim,processed}/   generated data (git-ignored, except taxonomy.json and .gitkeep)
docs/                  design notes, metrics definitions, benchmark guide, plan and status tracker
outputs/               generated results, checkpoints and benchmark runs (git-ignored)
scripts/               thin wrappers around the CLI, taxonomy and fixture generators, bench_embed.py, stop.sh
src/arxiv_mrl/
  cli.py               shared command-line entry point
  data/                collection, cleaning, categories, taxonomy, splits, tokenizer, text views, EDA, validation
  models/              BiGRU-attention encoder, Matryoshka wrapper, heads
  training/            datamodule, losses, Lightning module and trainer, contrastive pre-training
  evaluation/          metrics, retrieval, clustering, scoring, extraction, evaluator, plots
  embeddings/          text embedders (BoW/TF-IDF + SVD, Word2Vec, MiniLM) behind one interface
  benchmark/           grid planning, classifiers, tuning, runner, aggregation, significance, custom metrics
  utils/               config loading, reproducibility, run directories, logging
tests/                 unit and integration tests; tests/fixtures holds a small corpus
dags/, Makefile, pyproject.toml, uv.lock
```