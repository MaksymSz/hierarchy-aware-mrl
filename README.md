# Hierarchical arXiv classification with Matryoshka representations

A master's Advanced Data Mining project: classify scientific papers into their arXiv
primary category from title and abstract, using a text encoder trained from scratch.

```text
title + abstract → tokenizer → BiGRU + attention encoder (or RoPE Transformer) → 512-d embedding
                 → Matryoshka prefixes (32 … 512) → linear heads → group / archive / category
```

The research question is whether **hierarchy-aware Matryoshka representation learning (MRL)**
gives compact embeddings that keep classification accuracy and reflect the arXiv taxonomy,
compared with standard MRL, fixed-width encoders and text baselines.

No pretrained language model is used for the core encoders. Pretrained MiniLM appears only as a
zero-shot baseline in the benchmark.

**Status.** The data pipeline, the encoder training code (including contrastive pre-training),
the evaluation metrics and the embedding benchmark are implemented and tested on synthetic data
and on a small local sample. The full corpus (150k–250k papers) has not been harvested yet, and
no results from it exist. See [Status](#status) below.

For a full written reference (every module, metric and data step), see the project dictionary
in `.private/project-dictionary.md` (not committed).

## Setup

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/getting-started/installation/) and GNU Make.
Airflow runs on Linux or WSL2 only.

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
| `*_transformer` | same four, with the Transformer encoder | as above | as above |

**Encoders.** Every experiment also exists with the from-scratch RoPE/RMSNorm/SwiGLU Transformer
encoder, as `<experiment>_transformer` (`baseline_transformer`, `mrl_transformer`,
`hierarchical_transformer`, `hierarchy_mrl_transformer`). Each is the same experiment as its BiGRU
twin (same widths, heads and loss weights) with `model_config: model_transformer`, so the two
encoders are directly comparable. They train, evaluate and benchmark like any other experiment:

```sh
make train EXPERIMENT=hierarchy_mrl_transformer
make evaluate EXPERIMENT=hierarchy_mrl_transformer
```

`configs/benchmark.yaml` lists all eight as `ckpt:<experiment>`. `--model <name>` overrides an
experiment's model config for a one-off run (for example a Transformer run of `mrl`); such a run lands
in the same folder as the experiment's own runs, so prefer the `_transformer` experiments.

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
every width, with every classifier, and writes comparison tables, significance tests and figures.

```sh
make bench-plan                        # cell count and skipped widths; writes plan.json
make bench-embed FAMILY=baselines      # BoW/TF-IDF + SVD, Word2Vec, MiniLM
make bench-embed FAMILY=encoders       # trained checkpoints (skipped if none exist yet)
make bench-run SHARD=0/4               # resumable; run shards in parallel
make bench-metrics                     # custom research metrics (see below)
make bench-aggregate bench-significance bench-report
```

- **Embedders:** BoW-SVD, TF-IDF-SVD, Word2Vec (skip-gram and CBOW), MiniLM (zero-shot), and the
  eight trained encoders, four BiGRU and four Transformer (`ckpt:<experiment>`).
- **Widths:** 32, 64, 128, 256, 384, 512 (widths above an embedder's native size are skipped).
- **Reductions:** `prefix` and `pca` (PCA fitted on train). Nested embedders use `prefix` only.
- **Classifiers:** logistic regression, kNN (cosine), nearest centroid, hierarchical top-down logistic
  regression, random forest, XGBoost, MLP.
- **Tuning:** validation split only, a fixed trial budget per cell, and the test split is never used
  for selection.
- **Outputs** (`outputs/benchmark/<run_name>/`): per-cell JSONL results, saved predictions,
  `comparison.md`, `significance.md` (Friedman and Nemenyi), figures, and `custom_metrics.md`.

Custom metrics, defined in `docs/04-metrics.md`:

- **TWA**: accuracy with partial credit for near misses in the taxonomy.
- **CLA**: accuracy that counts cross-listed categories as correct. Its gap to plain accuracy shows
  how many "errors" are defensible labels.
- **Retention, AURC, d95**: how much quality survives compression to smaller widths.
- **HACE**: the headline score, combining TWA, its compression robustness and its full-width value.
- **TAS**: whether the embedding geometry mirrors the taxonomy.
- **CDI and linear-probe gap**: how much the classifier choice matters.

Details, caveats and config keys are in `docs/05-benchmark.md`.

## Airflow

Four DAGs, connected by Airflow assets. Set up on Linux or WSL2:

```sh
make workflow-install        # separate .airflow-venv with Airflow 3.1.8
make airflow-check           # DAG import and structure tests
make airflow                 # local standalone server
make airflow-trigger EXPERIMENT=hierarchy_mrl
make airflow-trigger-full                 # all three stages in order
make airflow-trigger-full STAGES="data benchmark"   # a subset
```

| DAG | Role |
| --- | --- |
| `arxiv_data_pipeline` | Harvest per domain, merge, validate, preprocess, EDA. Emits `arxiv://processed_dataset`. |
| `arxiv_encoder_training` | Trains the four experiments. Runs on the processed-dataset asset. Emits `arxiv://encoder_checkpoints`. |
| `arxiv_embedding_benchmark` | Benchmark grid, custom metrics, aggregation, significance, report. Runs on the checkpoints asset. |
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

## Status

| Area | State |
| --- | --- |
| Packaging, config validation, Make and CLI | Implemented and tested |
| OAI collector, cleaning, categories, taxonomy, splits, vocabulary, tensor cache | Implemented and tested. Run on a small local sample (about 2,800 papers); full harvest pending |
| Validation gates and EDA report | Implemented and tested |
| BiGRU-attention and RoPE Transformer encoders, Matryoshka heads, hierarchy-aware loss, Lightning training | Implemented and tested on synthetic data. Not yet trained on the real corpus |
| Contrastive pre-training and fine-tuning hand-off | Implemented and tested. Not yet run on real data |
| Classification, retrieval and clustering metrics; plots | Implemented and tested |
| Embedding benchmark and custom metrics | Implemented and run end to end on the local sample. Torch-dependent paths are verified only on synthetic data |
| Airflow DAGs (four) | Implemented. DAG tests need the Airflow environment |
| Trained encoder checkpoints from the full corpus | Not yet available |
| Temporal drift and per-year accuracy; paired bootstrap and McNemar tests | Not implemented |

Known issues and their resolutions are in `.private/problems/data_pipeline_issues.md`.

Verification: `make check` runs ruff, mypy and pytest. The Airflow tests run with `make airflow-check`
in the workflow environment.

## Repository layout

```text
configs/               data, preprocessing, model, training, pretrain, evaluation, benchmark YAML
configs/experiments/   the four experiment definitions
dags/                  Airflow DAGs
data/{raw,interim,processed}/   generated data (git-ignored, except taxonomy.json and .gitkeep)
docs/                  design notes, metrics definitions, benchmark guide, plan and status tracker
outputs/               generated results, checkpoints and benchmark runs (git-ignored)
scripts/               thin wrappers around the CLI, taxonomy and fixture generators
src/arxiv_mrl/
  cli.py               shared command-line entry point
  data/                collection, cleaning, categories, taxonomy, splits, tokenizer, text views, EDA, validation
  models/              BiGRU-attention and RoPE Transformer encoders, Matryoshka wrapper, heads
  training/            datamodule, losses, Lightning module and trainer, contrastive pre-training
  evaluation/          metrics, retrieval, clustering, scoring, extraction, evaluator, plots
  embeddings/          text embedders (BoW/TF-IDF + SVD, Word2Vec, MiniLM) behind one interface
  benchmark/           grid planning, classifiers, tuning, runner, aggregation, significance, custom metrics
  utils/               config loading, reproducibility, run directories, logging
tests/                 unit and integration tests; tests/fixtures holds a small corpus
dags/, Makefile, pyproject.toml, uv.lock
```

## Next steps

1. Harvest the full corpus with `make collect-all` and check the cleaning, category and split reports.
2. Train the four experiments on the full corpus and check that the training curves and checkpoints look
   sane.
3. Run the benchmark on the trained checkpoints and review the custom metrics (HACE, TAS, CDI) alongside
   classification accuracy.
4. Add temporal drift and bootstrap confidence intervals before writing up.
