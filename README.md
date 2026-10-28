# Hierarchical arXiv classification with Matryoshka representations

A master's Advanced Data Mining research project for primary-category classification
of scientific papers:

**Title + abstract → scratch BiGRU with attention → embedding → linear heads → category path**

The planned corpus contains **150,000–250,000 arXiv papers** (default: 200,000).
No pretrained models, embeddings or weights are used. Matryoshka prefix widths are
**32, 64, 128, 256 and 512**.

**Status: infrastructure and interfaces only.** Configuration validation and utility
tests run today. Collection, preprocessing orchestration, neural models, losses,
training and evaluation explicitly raise `NotImplementedError`. No dataset,
trained weights or experimental results are included.

## Setup

Install Python 3.12+, [uv](https://docs.astral.sh/uv/getting-started/installation/)
and GNU Make. From the repository root:

```sh
make setup
make check
make smoke
make build
```

`pyproject.toml` declares runtime dependencies (PyTorch, NumPy and PyYAML), development
tools (pytest, Ruff, mypy), and the isolated workflow dependency group.
`uv.lock` records resolved versions; `make setup` uses it without updating it.
`make lock` intentionally updates dependency resolution. `make format` fixes imports
and formatting. Editable installation makes `src/arxiv_mrl` importable without
changing `PYTHONPATH`. `make build` creates a wheel and source distribution in `dist/`.

The package supports Python 3.12+; use a Python version supported by the installed
PyTorch release. The repository does not require CUDA. Default development runs use CPU.
Windows supports the core project with Make on PATH; **Airflow runs in Linux/WSL2**.

## Repository layout

```text
.
├── configs/
│   ├── data.yaml
│   ├── model.yaml
│   ├── training.yaml
│   └── experiments/
│       ├── baseline.yaml
│       ├── mrl.yaml
│       ├── hierarchical.yaml
│       └── hierarchy_mrl.yaml
├── dags/
│   ├── arxiv_data_pipeline.py
│   ├── arxiv_encoder_training.py
│   └── arxiv_embedding_benchmark.py
├── data/{raw,interim,processed}/
├── docs/superpowers/{specs,plans}/
├── notebooks/
├── scripts/{collect_data,preprocess_data,train,evaluate}.py
├── src/arxiv_mrl/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── data/{collector,preprocessing,dataset,taxonomy}.py
│   ├── models/{encoder,classification_heads,mrl}.py
│   ├── training/{trainer,losses}.py
│   ├── evaluation/{evaluator,metrics,retrieval}.py
│   └── utils/{config,reproducibility,experiment,logging}.py
├── tests/
├── outputs/{checkpoints,logs,results}/
├── main.py
├── Makefile
├── pyproject.toml
├── uv.lock
├── .gitignore
└── README.md
```

Each component directory is a Python package. Existing IDE settings and local agent
skills are preserved. The original IDE demo in `main.py` is now a compatibility CLI.
Empty data/output/notebook directories are kept using `.gitkeep`; generated content
is ignored by Git. Existing staged IDE files are not removed from the index.

## Component responsibilities and interfaces

| Module | Responsibility / boundary |
| --- | --- |
| `data.collector` | Resumable OAI metadata acquisition; returns a raw manifest path. |
| `data.preprocessing` | Canonicalize versions, deduplicate, split chronologically, fit vocabulary on train; returns a processed manifest. Only text composition works now. |
| `data.dataset` | Immutable `PaperRecord`, typed example/batch contracts and PyTorch dataset skeleton. |
| `data.taxonomy` | Validated parent links, local JSON loading and variable-depth category paths. No official category mapping is bundled yet. |
| `models.encoder` | Random token embeddings, masked bidirectional GRU, attention pooling and 512-dimensional projection. |
| `models.classification_heads` | Linear heads indexed by embedding dimension and taxonomy level; class counts come from label maps. |
| `models.mrl` | Common fixed/MRL classifier composition; nested embeddings are leading prefixes of the same representation. |
| `training.losses` | Configured dimension/level weights, missing-level masks and the proposed hierarchy term. |
| `training.trainer` | Seeded PyTorch optimization, validation selection and checkpoint persistence. |
| `evaluation.metrics` | Accuracy, macro/micro F1 and consistency of independently predicted hierarchy paths. |
| `evaluation.retrieval` | Held-out cosine retrieval: precision@k, recall@k and MRR at each prefix width. |
| `evaluation.evaluator` | Checkpoint-to-results orchestration with a shared comparison schema. |
| `evaluation.plots` | PNG plots written by `evaluate` next to `metrics.json` (`plots/`): metrics vs width, group/category confusion, per-class F1, UMAP. Disable with `--no-plots` or `evaluation.plots: false`. |
| `utils` | Strict YAML loading, seeds, logging, safe run names and resolved-config snapshots. |
| `cli`, `scripts`, `Makefile`, `dags` | Shared stage entry points and manually triggered task ordering. |

Encoder input is `token_ids: [B,T]` plus boolean `attention_mask: [B,T]`.
The encoder returns `[B,512]`; classification logits are
`dict[dimension, dict[level, Tensor[B,C_level]]]`. Targets and validity masks are
per level, with shape `[B]`. Missing archives are masked, not represented by
fabricated classes. A future collate function converts `PaperExample` to `PaperBatch`.
`PaperDataset` receives the shared training-fitted vocabulary, per-level label maps,
taxonomy and token limit explicitly. `ClassificationLoss` receives the same label
maps to relate tensor class indices to taxonomy node IDs.

## Four experiments

Shared YAML files are loaded with one selected experiment; unknown/missing keys,
invalid dimensions, unsupported pretrained settings and incompatible variants fail.
Values in these files are initial research settings, not tuned or validated findings.

| Config name | Representation | Supervised heads |
| --- | --- | --- |
| `baseline` | Fixed (default 512; configurable single supported width) | Primary category |
| `mrl` | Nested 32/64/128/256/512 prefixes | Primary category at each width |
| `hierarchical` | Fixed | Group/archive/category, masking absent levels |
| `hierarchy_mrl` | Nested prefixes | Hierarchy heads and hierarchy term at each width |

The experiment files declare `dimension_weights` and `loss_weights`. Training YAML
selects the loss, seed, optimizer settings, checkpoint metric and evaluation metrics.
Only cross-entropy is currently an accepted planned loss; additional choices should
be added with their implementations and tests. The mathematical hierarchy loss,
prefix normalization and head-sharing policy remain research decisions.

```sh
make validate EXPERIMENT=hierarchy_mrl
make train EXPERIMENT=mrl ARGS="--validate-only"
make pipeline EXPERIMENT=baseline ARGS="--validate-only"
```

Validation loads configuration only: it does not check for future data, create a
run, download anything or train. Without `--validate-only`, unfinished stage commands
fail with a traceback and nonzero exit. `make pipeline` runs stages sequentially and
stops on failure; it will not present a successful placeholder workflow.

Direct entry points are also available after setup:

```sh
uv run arxiv-mrl validate --experiment mrl
uv run python scripts/train.py --validate-only
uv run python -m arxiv_mrl validate
```

Use `--root /path/to/repository` when invoking the CLI outside the repository root.
Configs and artifact paths refer to that root. Configs are research files in the
checkout rather than packaged wheel resources. A future evaluation accepts an
explicit `--checkpoint` path; checkpoint handoff between Airflow tasks remains to be
implemented along with training manifests.

## Data and taxonomy contracts

Acquire title/abstract metadata through arXiv's OAI endpoint, with checkpointed
resumption, provenance and rate-limit handling. Bulk metadata harvesting is described
in [arXiv's bulk-access documentation](https://info.arxiv.org/help/bulk_data.html).
Do not crawl individual abstract pages to collect this corpus.

`PaperRecord` preserves canonical arXiv ID, title, abstract, original submission date,
explicit primary category, and all cross-listed categories. Do not substitute an OAI
update/datestamp for the first submission date or infer primary category from a
sorted category list. Canonicalize version IDs before deduplication; identify normalized
text duplicates across IDs, retain a deterministic representative, and group by the
earliest original date before splitting. Date ties must stay in the same split.
Corpus selection and actual date boundaries go in the processed manifest. Fit
vocabulary and label mappings using training data; explicitly report categories
unseen in training rather than silently removing them from the test set.

Use the [official arXiv taxonomy](https://arxiv.org/category_taxonomy) to create a
versioned local `data/interim/taxonomy.json` artifact. Its schema is:

```text
{ "source": <official URL>, "version": <snapshot date or digest>,
  "nodes": [{"id": <unique ID>, "level": "group" | "archive" | "category",
             "parent": <parent ID or null>}, ...] }
```

Use namespaced group/archive IDs to avoid collisions with category IDs. Some paths
have a distinct archive node; others are group/category. Explicitly handle historical
aliases and retired categories when creating the mapping. The tests contain a tiny
fixture to check traversal; it is **not** a usable or complete arXiv taxonomy.

## Reproducibility, artifacts and comparison

Seed helpers cover Python, NumPy, PyTorch and DataLoader workers. Pass a seeded
`torch.Generator` to future DataLoaders as well. Deterministic Torch operations are
enabled by default, which can reject unsupported operations. Fix data manifests,
dependency versions, hardware and ordering too; a seed alone does not guarantee
identical results across platforms. Set `PYTHONHASHSEED` before Python startup if
future processing depends on hashed iteration order.

The provided `create_run` helper uses:

```text
outputs/<experiment>/<UTC timestamp>-<unique suffix>/
├── config.yaml
├── environment.json
├── checkpoints/          # planned: best.pt, last.pt
├── logs/                 # planned: run.log, epoch history
└── results/              # planned: metrics.json, predictions, retrieval metrics
```

It refuses existing run IDs. The top-level output folders are reserved placeholders;
actual future runs should use the per-experiment layout. CLI logs go to stderr.
Run file logging and model checkpoint writing are scaffolded, not implemented.
Checkpoints must carry model/optimizer and RNG states, vocabulary, label mappings,
resolved configuration and dataset/taxonomy provenance. Never overwrite another run.

Planned comparison rows contain experiment, seed, dimension, split, manifest/taxonomy
identifiers and metrics. Compare all four variants on identical manifests and seeds,
reporting per-dimension accuracy/F1, hierarchy consistency and retrieval metrics.
Measure hierarchy consistency on independent predictions before constrained decoding;
reconstructing ancestors from a category always produces a valid path. Retrieval
requires disjoint queries/corpus, defined ties and zero-relevance handling, and bounded
memory. No comparison table of fabricated results is provided.

## Airflow workflow (Linux / WSL2)

Airflow's [supported platforms](https://airflow.apache.org/docs/apache-airflow/stable/installation/prerequisites.html)
require POSIX; Windows users should run this section inside WSL2. Create the ML
environment with `make setup` inside that environment too; do not reuse a Windows
`.venv`. Keep both `uv` and `make` on the Airflow worker's PATH.

```sh
make workflow-install     # separate .airflow-venv, Python 3.12 by default
make airflow-check        # import real DAG and verify its graph
make airflow              # foreground local standalone service
# In another terminal, after the service is ready:
make airflow-trigger EXPERIMENT=hierarchy_mrl
```

Installation uses the pinned Airflow version from the workflow dependency group and
the [official version/Python constraints](https://airflow.apache.org/docs/apache-airflow/3.1.8/installation/installing-from-pypi.html).
`AIRFLOW_PYTHON` is configurable if matching constraints exist and the version is at least 3.12.
Airflow artifacts stay under ignored `.airflow/`.

The DAG has `schedule=None`, no catchup, no retries and one active run:
`collect → preprocess → train → evaluate`. It calls the same Make targets with a
validated experiment parameter. Parsing performs no acquisition or model work.
Triggering it today fails at the unimplemented collector; it does not claim success.
The standalone service is for local development, not a deployed shared system.

## Training stages: contrastive pre-training, then supervised fine-tuning

```sh
make pretrain EXPERIMENT=mrl                    # stage 1: self-supervised, no labels
make train EXPERIMENT=mrl INIT_FROM=latest      # stage 2: fine-tune from that encoder
make train EXPERIMENT=mrl                       # optional: from scratch, for comparison
make evaluate EXPERIMENT=mrl                    # newest `train` run
```

Stage 1 trains the encoder on the training split only, ignoring labels. Two augmented
views of each paper (random contiguous crop, token dropout, plus the encoder's own
dropout) are positives; the other papers in the batch are negatives (symmetric InfoNCE).
The loss is applied to every active Matryoshka prefix of the L2-normalized embedding.
All four experiments pre-train the same way; the taxonomy is used only in stage 2.
Stage 2 loads the encoder weights into a fresh model with new heads, trains the heads
for `finetune_freeze_epochs`, then unfreezes the encoder at `finetune_encoder_lr_scale`
times the base learning rate. Settings live in `configs/pretrain.yaml`; pre-training
runs are written to `outputs/pretrain-<experiment>/`, and the fine-tuned run records
`init_from` in its provenance and in `metrics.json`.

## Implemented versus scaffolded

- **Implemented:** packaging and lockfile, YAML config validation, four experiment
  definitions, record/tensor types, text composition, taxonomy validation/traversal
  and JSON loading, seed helpers, run-directory/config/environment snapshots, stderr
  logging, CLI validation, script entry points, Make targets and a manual Airflow DAG.
- **Also implemented:** the OAI collector, preprocessing and tensor cache, the BiGRU
  attention encoder, per-width heads, MRL forward pass, hierarchy-aware loss,
  Lightning trainer and checkpoints, contrastive pre-training, classification,
  retrieval and clustering metrics, and checkpoint evaluation.
- **Not yet implemented:** the Phase 2 baseline benchmark grid (`arxiv-mrl bench`)
  and result comparison across experiments.
- **Verification:** `make check` runs Ruff, mypy and pytest. Core tests require no
  network or dataset. The runtime DAG test skips without Airflow; run
  `make airflow-check` in the supported environment to cover it.

## Next implementation steps

1. Build the resumable metadata collector and official versioned taxonomy; validate
   primary-category extraction on a small real sample before collecting the full corpus.
2. Implement canonicalization/deduplication, chronological manifests, train-only
   vocabulary and masked batches. Test leakage and date ties on controlled fixtures.
3. Implement the scratch BiGRU attention baseline with training and evaluation on
   a small subset, then add MRL and hierarchy losses incrementally using the same
   data manifests, seeds and result schema.
