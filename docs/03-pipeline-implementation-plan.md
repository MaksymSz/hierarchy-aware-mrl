# 03 — Implementation Plan: Preprocessing, Benchmark Grid, Metrics & Orchestration

> **Audience:** engineers and researchers implementing the data, benchmark, metrics, and orchestration systems. <br>
> **Scope owner:** pipeline / data / benchmark / metrics / Airflow. The custom encoders
> (BiGRU, MRL, hierarchy-aware MRL — `src/arxiv_mrl/models/*`, `src/arxiv_mrl/training/*`)
> belong to the **model owner** and are *out of scope* here except for the integration
> contract in §2.
>
> Read together with `docs/00-initial-setup.md`, `docs/01-data-pipeline.md`,
> `docs/02-architecture-and-benchmark.md`.

---

## Global Engineering Rules

The following core principles apply across all implementation stages:

1. **Tooling:** dependencies through `pyproject.toml` + `uv lock`; run with `uv run --locked`.
   Code must pass `ruff check`, `ruff format --check`, `mypy --strict` (existing config) and `pytest`.
2. **Config-driven:** every tunable lives in YAML under `configs/`, loaded via a frozen dataclass
   with strict validation in the style of `src/arxiv_mrl/utils/config.py` (unknown/missing keys = error).
3. **One CLI:** every stage is a subcommand of `arxiv-mrl` (`src/arxiv_mrl/cli.py`), exposed as a
   `make` target, and called from Airflow. No logic in DAG files or Makefile.
4. **Fit on train only.** Anything stateful (vocabulary, stop-word lists derived from DF, phrase
   models, IDF, SVD/PCA, scalers, class weights, Word2Vec) is fitted on the train split and only
   applied to val/test.
5. **Artifacts are content-addressed.** Every derived artifact lives under a directory keyed by
   the fingerprint of its inputs (see A3) and carries a `meta.json` (inputs, config hash,
   git SHA, created_at, row counts). Re-running a stage with identical inputs is a no-op.
6. **Never fabricate numbers.** Missing grid cells are `NaN` with a reason, never placeholders.
7. **Tests use the tiny fixture corpus** (`tests/fixtures/mini_corpus.jsonl`, created in A5);
   no network access in tests.
8. **Determinism:** all randomness takes `seed` from config; use `utils/reproducibility.py`.

---

## 1. Current-state audit

### 1.1 What already exists and works (keep)

| Area | Where | Status |
|---|---|---|
| Resumable OAI-PMH harvesting, retries, 503/Retry-After, page cache, per-domain sets | `data/collector.py`, `data/domains.py` | ✅ works |
| Ingest-time cleaning: NFKC, whitespace collapse, version-stripped IDs | `collector.clean_text`, `canonicalize_arxiv_id` | ✅ minimal |
| Merge per-domain manifests with ID dedup | `collector.merge_manifests` | ✅ |
| Official taxonomy artifact (161 nodes: 8 groups, 4 archives, categories) | `data/interim/taxonomy.json`, `scripts/create_taxonomy.py`, `data/taxonomy.py` | ✅ |
| Two-pass dedup (canonical ID, text hash) | `data/preprocessing.deduplicate_records` | ✅ |
| Chronological 80/10/10 split with date-tie handling | `preprocessing.split_records` | ✅ |
| Train-only vocabulary + label maps (group/archive/category) | `fit_vocabulary`, `fit_label_maps` | ✅ |
| Tensor cache + POS-tag BoW | `data/dataset.py` | ✅ (consumed by model owner) |
| Strict YAML config validation, run directories | `utils/config.py`, `utils/experiment.py` | ✅ |
| CI (lint, mypy, tests, DAG integrity) | `.github/workflows/` | ✅ |
| Airflow DAG with ingest fan-out, preprocessing TaskGroup | `dags/arxiv_mrl_pipeline.py` | ⚠️ bugs (below) |
| Metrics / retrieval / evaluator | `evaluation/*.py` | ❌ stubs (`NotImplementedError`) |
| Baseline embedders, classifier grid, benchmark DAG, tracking | — | ❌ not started |

### 1.2 Problems found (with evidence) — must fix

The checks behind this table were run on the current `data/` (7,797 processed papers, 8 domains × 1,000 harvested).

| ID | Problem | Evidence | Fixed in |
|---|---|---|---|
| P1 | **DAG ignores `params.domains` for ingest** (always the hard-coded 8), but `merge_manifests` uses `params.domains` whose default is `["cs","math"]` → 8 domains harvested, only 2 merged. | `dags/arxiv_mrl_pipeline.py` `DEFAULT_DOMAINS` vs `Param(["cs","math"])` | A1 |
| P2 | `make airflow-trigger` sends `target_papers`; the DAG expects `target_papers_per_domain`. Docs mention DAG id `arxiv_mrl_pipeline`, code uses `arxiv_mrl_research`. | `Makefile`, DAG `params` | A1 |
| P3 | **Harvest takes the first N records of each set in OAI order = the oldest papers.** Split dates: train 1993-03→2017-12, val 2017-12→2018-05, test 2018-05→2019-11. Domains enter the stream at different times (e.g. `econ` only exists from 2017), so the chronological split mixes up **time with domain**, and the class distribution differs between train and test. | `manifest.jsonl` split date ranges | A2 |
| P4 | **Legacy/alias categories not normalized.** The largest class is `astro-ph` (952 papers), a pre-2009 label from before astro-ph was split into subcategories. Old archives (`alg-geom`, `chao-dyn`, `cmp-lg`, …) and alias pairs (`math.IT`=`cs.IT`, `math.ST`=`stat.TH`, …) split one concept into several labels. | `primary_category` value counts | B2 |
| P5 | **Tokenization is `str.split()`**: punctuation stays attached (`model.` ≠ `model`), case preserved, LaTeX fragments become vocabulary. 12% of abstracts contain `$…$` math. | `fit_vocabulary`, `encode_paper_record` | B3–B4 |
| P6 | **Long tail and unseen classes.** 117 primary categories, 26 with < 5 papers, 3 test categories unseen in train. Unseen labels get `target_mask=False`, so they **silently drop out of evaluation**. | label maps, split check | B2, B7 |
| P7 | **Stale caches.** `_ensure_split` reuses `manifest.pkl` whenever it exists; `build_tensor_cache` skips any existing `<idx>.pt`. After a re-harvest, old artifacts are reused silently. Symptom: `data/raw/manifest.jsonl` currently has 0 lines while `data/processed/` holds 7,797 rows from an earlier run. | `preprocessing.py`, `dataset.py` | A3 |
| P8 | Docs claim Lightning, MLflow, Hydra, torchmetrics are installed; `pyproject.toml` has none of them. | `docs/00`, `pyproject.toml` | A4 |
| P9 | `load_config` hard-requires `classifier: linear`, `pretrained: false` and a fixed metric tuple. These are correct for the *encoder* experiments but block the benchmark → add a **separate** `benchmark.yaml` (don't loosen the encoder config). | `utils/config.py` | C1 |
| P10 | 200k individual `.pt` files are slow on macOS/HFS and in Airflow; the benchmark needs columnar storage. | `data/processed/tensors/` | B4 / C1 |

**Opportunity spotted:** 73.6% of papers are cross-listed in more than one category. That is free
hierarchy/ambiguity signal, and it feeds the custom metrics in E4.

---

## 2. Integration contract with the model owner (do this first, agree on it together)

The benchmark treats **every** representation the same way. The friend's checkpoints plug
in through an adapter; nothing else in the benchmark knows about BiGRU/MRL internals.

```python
# src/arxiv_mrl/embeddings/base.py
class Embedder(Protocol):
    name: str  # registry key, e.g. "tfidf_svd", "bigru_hmrl"
    text_view: str  # which preprocessed view it consumes: "raw" | "neural" | "sparse" | ...
    max_dim: int  # width of the full vector
    nested: bool  # True if leading prefixes are meaningful (MRL, SVD/LSA, PCA)
    supervised: bool  # True if fitting uses labels (needed for fairness reporting)

    def fit(self, train: Corpus) -> "Embedder": ...  # no-op for frozen/pretrained/checkpoint
    def transform(self, corpus: Corpus) -> np.ndarray: ...  # [N, max_dim] float32
    def save(self, path: Path) -> None: ...
    @classmethod
    def load(cls, path: Path) -> "Embedder": ...
```

* `Corpus` = a thin dataclass wrapping a pandas DataFrame with `arxiv_id`, the requested text view,
  labels and split.
* **Model owner provides:** a checkpoint format + a function
  `encode(checkpoint: Path, token_ids, attention_mask) -> Tensor[B, 512]`. **You write** the
  adapter `CheckpointEmbedder` (`nested=True` for MRL variants, `False` for fixed variants).
* **You provide to the model owner:** the `neural` text view + vocabulary (B4), label maps,
  class weights (B6), the shared metrics module (E1–E4), and the MLflow server (E6).
  Changing tokenization (P5) changes their tensor cache, so **agree on B3/B4 before they train.**
* **Shared, owned by you:** `evaluation/metrics.py`, `evaluation/retrieval.py`. The model owner calls
  them for validation-time model selection, so the numbers match the benchmark.

---

## 3. Target architecture

```text
configs/
  data.yaml, model.yaml, training.yaml, experiments/*.yaml   (existing: encoder side)
  preprocessing.yaml   (NEW: cleaning rules, tokenizer, views, imbalance policy)
  benchmark.yaml       (NEW: embedders × dims × classifiers grid, budgets, seeds)
  tracking.yaml        (NEW: MLflow URI, experiment naming)

src/arxiv_mrl/
  data/      collector.py, preprocessing.py, cleaning.py (NEW), categories.py (NEW),
             tokenization.py (NEW), text_pipeline.py (NEW), validation.py (NEW), eda.py (NEW),
             fingerprint.py (NEW)
  embeddings/  base.py, registry.py, store.py, reduction.py, sparse.py, word2vec.py,
               transformer.py, checkpoint.py, textcnn.py (optional)              (all NEW)
  benchmark/   grid.py, classifiers.py, tuning.py, runner.py, aggregate.py,
               significance.py, report.py                                         (all NEW)
  evaluation/  metrics.py, hierarchical.py (NEW), retrieval.py, custom.py (NEW)
  tracking/    mlflow_utils.py (NEW)

dags/
  arxiv_data_pipeline.py        (refactor of current DAG)
  arxiv_encoder_training.py     (model owner fills tasks; you provide skeleton)
  arxiv_embedding_benchmark.py  (NEW)
  common.py                     (NEW: shared operator factory, callbacks, pools)

artifacts/<data_fingerprint>/
  processed/ views/<view>.parquet, label_maps.json, class_weights.json, splits.parquet
  embeddings/<embedder>/{train,val,test}.npy + meta.json + model/
  benchmark/results.parquet, predictions/<cell_id>.parquet
outputs/reports/<data_fingerprint>/ eda/, benchmark/
```

---

## 4. Task cards

Order: **A (foundation) → B (preprocessing) → C (embedders) + E1–E3 (metrics) in parallel →
D (classifiers) → E4–E6 → F (Airflow) → G (analysis)**. F1 can start as soon as A is done and grows
with each phase.

### Implementation Status Tracker

| Task | Title | Status | Notes / Fixes |
|---|---|---|---|
| **A1** | Fix DAG parameter bugs | ✅ **COMPLETED** | Fixed P1, P2 (`arxiv_data_pipeline`, `target_papers_per_domain`, dynamic mapping) |
| **A2** | Date-windowed, quota-based harvesting | ✅ **COMPLETED** | Fixed P3 (OAI `from`/`until`, submission date filter, per-category cap) |
| **A3** | Fingerprinted artifacts and cache invalidation | ✅ **COMPLETED** | Fixed P7 (`data/fingerprint.py`, sha256 input/config cache invalidation) |
| **A4** | Dependency groups | ✅ **COMPLETED** | Fixed P8 (`bench`, `tracking`, `quality` in `pyproject.toml`) |
| **A5** | Tiny fixture corpus for tests | ✅ **COMPLETED** | Test isolation (`tests/fixtures/mini_corpus.jsonl`, `conftest.py`) |
| **B1** | Data-cleaning module with funnel report | ⏳ **NEXT UP** | Text cleaning rules, filters, `cleaning_report.json` |
| **B2** | Category normalization & rare-class policy | ⏳ Pending | Aliases, legacy archives, rare-class policy |
| **B3** | Rule-based tokenizer | ⏳ Pending | Delimiters, numeric punct, abbreviations |
| **B4** | Normalization steps and text views | ⏳ Pending | Views parquet, stateful steps fit on train only |
| **B5** | Vocabulary statistics and Zipf analysis | ⏳ Pending | EDA, rank-frequency, Zipf fit |
| **B6** | Class-imbalance handling | ⏳ Pending | Effective number of samples weights |
| **B7** | Split audit & data quality test suite | ⏳ Pending | Pandera schema, split leakage checks |

---

### Phase A: Fix the foundation (✅ COMPLETE)

#### A1: Fix DAG parameter bugs — ✅ COMPLETED
* **Context:** `dags/arxiv_mrl_pipeline.py`, `Makefile`, `tests/test_airflow.py`.
* **Build:**
  * Ingest tasks use **dynamic task mapping** over `params.domains`
    (`BashOperator.partial(...).expand(env=...)` or a `@task` returning the domain list); remove the
    hard-coded list from the DAG and read the defaults from `configs/data.yaml` (new key `domains`).
  * One param name everywhere: `target_papers_per_domain`; fix `make airflow-trigger`.
  * DAG id `arxiv_data_pipeline` (rename file); update docs/00 and docs/02 to match.
* **Accept:** triggering with `domains=["cs","stat"]` creates exactly 2 ingest task instances and merge
  receives the same 2. DAG test asserts this.

#### A2: Date-windowed, quota-based harvesting (fixes P3) — ✅ COMPLETED
* **Context:** `data/collector.py` (`_fetch_page`, `harvest`), `configs/data.yaml`.
* **Build:**
  * New config keys: `date_window: {from: "2019-01-01", until: "2024-12-31"}`,
    `per_category_cap` (e.g. 3000), `domains`, `per_domain_target`.
  * Pass OAI-PMH `from`/`until` on the first `ListRecords` request. Note: OAI datestamps are
    *last-modified* dates, so **also post-filter on `submitted_at`** (the `<created>` date) to keep
    only papers first submitted inside the window.
  * Per-category cap while harvesting, so the head classes don't eat the whole budget; record
    accept/reject counts per reason in `provenance.json`.
  * Store the window and caps in provenance.
* **Accept:** unit tests with recorded XML fixtures check that the `from`/`until` params are sent, that
  out-of-window papers are rejected and that the cap is enforced. On a 1k-per-domain run, every split
  contains every domain (log the domain × split table).

#### A3: Fingerprinted artifacts and cache invalidation (fixes P7) — ✅ COMPLETED
* **Context:** `preprocessing.py`, `dataset.py`, `utils/experiment.py`.
* **Build:** `data/fingerprint.py`:
  `fingerprint(inputs: list[Path], config: dataclass) -> str` (sha256 of the input file hashes, the
  canonical JSON of the config and the code version). Every stage writes to
  `artifacts/<fp>/<stage>/` plus `meta.json`; it skips only if `meta.json` exists **and** the
  fingerprint matches. Replace the `exists()` shortcuts in `_ensure_split` and `build_tensor_cache`.
  Add `arxiv-mrl artifacts ls|gc`.
* **Accept:** a test changes one raw record and checks that split, vocab and tensors are rebuilt;
  with identical inputs nothing is rewritten (check mtimes).

#### A4: Dependency groups (fixes P8) — ✅ COMPLETED
* **Build:** add groups to `pyproject.toml`:
  * `bench`: `scikit-learn`, `xgboost`, `lightgbm` (optional), `scipy`, `gensim`,
    `sentence-transformers`, `pyarrow`, `optuna`, `matplotlib`, `seaborn`, `umap-learn`,
    `scikit-posthocs` (Nemenyi / critical-difference test).
  * `tracking`: `mlflow`.
  * `quality`: `pandera`.
  Update `make setup` to include them, and correct docs/00 so it matches reality.
* **Accept:** `uv lock` succeeds; CI green; `make setup` installs everything.

#### A5: Tiny fixture corpus for tests and CI smoke — ✅ COMPLETED
* **Build:** `tests/fixtures/mini_corpus.jsonl`, about 400 real records sampled from the current raw
  manifests (≥ 4 groups, ≥ 12 categories, some LaTeX, some legacy categories, some duplicates and
  versioned IDs), plus a `mini_taxonomy.json` subset. A `conftest.py` fixture builds a temp repo root.
* **Accept:** used by every later test; the full pipeline runs on it in < 2 min on CPU.

---

### Phase B: Advanced preprocessing

Design: one composable `TextPipeline` of named `TextStep`s, configured in
`configs/preprocessing.yaml`. It produces several **text views**, each tuned to a family of embedders.
Each embedder declares which view it consumes. All views are persisted as columns of
`artifacts/<fp>/processed/views/<view>.parquet` (token lists stored as `list<string>`).

```yaml
# configs/preprocessing.yaml (proposal)
cleaning:
  min_abstract_tokens: 20
  max_abstract_tokens: 600
  drop_withdrawn: true            # "This paper has been withdrawn", "withdrawn by the author"
  english_only: true              # stop-word-ratio heuristic, threshold 0.15
  latex: placeholder              # placeholder | strip | keep   ($x^2$ -> <math>; \alpha -> alpha)
  replace: {url: "<url>", email: "<email>", arxiv_id: "<arxiv>", doi: "<doi>", number: "<num>"}
categories:
  resolve_aliases: true
  legacy_map: data/interim/legacy_categories.json
  min_support_train: 50           # below -> merged into parent (archive/group) or dropped
  rare_policy: merge_to_parent    # merge_to_parent | drop | keep
tokenizer:
  keep_numeric_punct: true        # 3.14, 1,000, 12:30 stay one token
  abbreviations: [e.g., i.e., et al., etc., fig., eq., vs., resp., cf., approx.]
  keep_internal_apostrophes: true # isn't, Smiths'
  hyphens: keep_compounds         # keep_compounds | split | split_numeric_ranges
views:
  raw:    []                                        # tokenizer only (transformers get the cleaned string)
  neural: [lowercase]                               # BiGRU / Word2Vec / TextCNN (keeps stopwords & order)
  sparse: [lowercase, remove_punct, remove_stopwords, lemmatize_pos]
  sparse_stem: [lowercase, remove_punct, remove_stopwords, stem_snowball]
  sparse_ngrams: [lowercase, remove_punct, remove_stopwords, lemmatize_pos, phrases]
stopwords:
  base: nltk_english
  domain_df_threshold: 0.30       # tokens in >30% of TRAIN docs in >=80% of groups => domain stopword
  extra: [paper, propose, proposed, show, result, results, approach, method, study]
abbreviation_expansion: data/interim/abbreviations.json   # w.r.t. -> with respect to, ...
spelling_correction: false        # see B4 note
imbalance:
  class_weight: effective_number   # none | balanced | effective_number (Cui et al. 2019, beta=0.999)
  train_cap_per_class: null        # optional undersampling cap for the head classes
```

#### B1: Data-cleaning module with a cleaning funnel report
* **Context:** `collector.clean_text`, `preprocessing.py`.
* **Build:** `data/cleaning.py`, with each rule as a pure function returning `(keep: bool, reason)` or
  transformed text:
  * HTML entity unescape, accent/Unicode normalization (NFKC already exists, extend it), control chars.
  * LaTeX handling: inline/display math (`$…$`, `$$…$$`, `\(...\)`) → `<math>` placeholder; commands
    with a textual meaning (`\alpha`, `\emph{x}` → `alpha`, `x`); remove the rest.
  * Entity replacement: URLs, e-mails, arXiv IDs, DOIs → placeholders; numbers → `<num>` (in the
    sparse views only, configurable).
  * Record filters: withdrawn papers, too-short/too-long abstracts, non-English (stop-word-ratio
    heuristic; no heavy dependency), empty title.
  * **Cleaning funnel**: `cleaning_report.json` with the count removed by each rule, and 5 before/after
    examples per transforming rule (extend the existing Airflow log table from docs/01 §7.3).
* **Accept:** a unit test per rule (positive and negative cases); the funnel numbers add up
  (`in = out + Σ removed`).

#### B2: Category normalization and the rare-class policy (fixes P4, P6)
* **Build:** `data/categories.py` + `data/interim/legacy_categories.json` (source and date noted in the file):
  * **Aliases** (same concept, two codes): `math.IT→cs.IT`, `math.ST→stat.TH`? Pick **one canonical
    side per pair** consistently and document it. Known pairs: `cs.NA/math.NA`, `cs.SY/eess.SY`,
    `econ.GN/q-fin.EC`, `math.IT/cs.IT`, `math.MP/math-ph`, `math.ST/stat.TH`.
  * **Legacy archives**: `alg-geom→math.AG`, `dg-ga→math.DG`, `funct-an→math.FA`, `q-alg→math.QA`,
    `chao-dyn→nlin.CD`, `solv-int→nlin.SI`, `patt-sol→nlin.PS`, `adap-org→nlin.AO`, `comp-gas→nlin.CG`,
    `mtrl-th→cond-mat.mtrl-sci`, `supr-con→cond-mat.supr-con`, `acc-phys→physics.acc-ph`,
    `ao-sci→physics.ao-ph`, `atom-ph→physics.atom-ph`, `chem-ph→physics.chem-ph`,
    `bayes-an→physics.data-an`, `plasm-ph→physics.plasm-ph`, `cmp-lg→cs.CL`.
    **Verify every entry against the official taxonomy page before committing.**
  * Un-subdivided archive labels (`astro-ph`, `cond-mat` without a subcategory): the A2 date window
    mostly removes them. Otherwise, label only the archive level (category target masked) or drop them,
    as configured.
  * Apply the same normalization to the `categories` cross-list (dedupe after mapping) and store it as
    `secondary_categories`.
  * Rare-class policy using **train** counts: `merge_to_parent` relabels to the archive/group node
    (add a synthetic `<archive>.other` category in the taxonomy artifact), or `drop`.
  * **Unseen-in-train policy:** val/test papers whose category is not in the train label map are
    **reported** (count per split) and excluded from category metrics, but kept for group-level
    metrics. Never dropped silently.
* **Accept:** tests for each mapping kind; `label_report.json` holds the class counts per split before
  and after normalization.

#### B3: Rule-based tokenizer (Tokenization, handling delimiters)
* **Build:** `data/tokenization.py` → `tokenize(text, cfg) -> list[str]` implementing academic text tokenization rules:
  1. space/tab/newline always delimit;
  2. punctuation between digits stays inside the number (`3.14`, `1,000`, `12:30`);
  3. periods in known abbreviations stay (`e.g.`, `et al.`);
  4. internal apostrophes stay (`isn't`, `Smiths'`);
  5. hyphen policy: compounds (`state-of-the-art`) kept or split; numeric ranges (`10-20`) → `10`, `-`, `20`.
  Placeholders (`<math>`, `<url>`, …) are atomic tokens.
* **Accept:** a parametrized test table that includes edge-case scientific text examples; the tokenizer
  runs at ≥ 20k abstracts/s on one core (benchmark test marked `slow`).

#### B4: Normalization steps and text views (Preprocessing steps, stemming vs. lemmatization, n-grams)
* **Build:** `data/text_pipeline.py`. Steps, all fit-on-train where stateful:
  * `lowercase`; `remove_punct`; `remove_stopwords` (NLTK English plus **domain stop words derived from
    document frequency** on train, per config, written to `stopwords_domain.txt` for inspection);
  * `expand_abbreviations` (dictionary; scientific shorthand such as `w.r.t.`, `i.i.d.`, `s.t.`);
  * `stem_porter`, `stem_snowball`;
  * `lemmatize_pos`: WordNet lemmatizer with **POS tags from `nltk.pos_tag` mapped to WordNet POS**
    (without POS, WordNet treats everything as a noun). Reuse the POS tagging that
    already exists in `dataset.py`;
  * `phrases`: collocation/phrase detection (gensim `Phrases`, fitted on train) → `neural_network`;
  * n-grams are produced in the vectorizers (C2), not stored.
  * **Spelling correction**: implement it as an optional step and keep it *disabled*. Justify this in the
    report: scientific vocabulary (e.g. `Hamiltonian`, `ResNet`, gene names) is out-of-dictionary, and
    correction corrupts it. Include a measured example: % of tokens a corrector would change on 1k
    abstracts.
  * Persist the views to parquet (fixes P10 for the benchmark). Add an `arxiv-mrl preprocess --step
    views` CLI step. **Coordinate with the model owner:** the tensor cache should be built from the
    `neural` view.
* **Accept:** per-step unit tests; a test that stateful steps fit on train only (inject a token that
  appears only in test and assert it is not in the domain stop-word list or the phrase model);
  `views_report.json` (vocab size, mean length, OOV rate on val/test per view).

#### B5: Vocabulary statistics and Zipf analysis (Zipf's law, BoW, TF)
* **Build:** in `data/eda.py`: per view, the rank-frequency table; a log-log linear fit (slope, R²);
  **outliers** from the fit (residual > 2σ) listed as anomalous terms; vocabulary size vs.
  `min_df`; type/token ratio; OOV rate val/test vs. train vocabulary (also a temporal-drift signal).
* **Accept:** the plots and a JSON summary are produced on the fixture corpus.

#### B6: Class-imbalance handling
* **Build:** `class_weights.json` per level (group/archive/category) from **train** counts:
  `balanced` and `effective_number` (`(1-β)/(1-β^n_c)`). An optional `train_cap_per_class`
  undersampler (seeded). Frequency buckets (head / mid / tail tercile of train counts) saved for
  bucketed metrics (E1). The model owner's loss and all classifiers that support `class_weight` /
  `sample_weight` read the same file.
* **Accept:** weights sum/normalization is tested; buckets cover all classes.

#### B7: Split protocols and leakage checks
* **Build:** keep the chronological split as the **primary** protocol. Add `stratified_random`
  (stratified by category, seeded) as a **secondary** protocol, used only to measure temporal drift
  (E4.7). Both are stored in `splits.parquet` (`arxiv_id, split_chrono, split_random`).
* **Leakage checks** (go into B8): no canonical ID in two splits; no text hash in two splits; vocabulary,
  IDF, SVD and stop words fitted on train only (assert via meta).

#### B8: Data validation / quality gate
* **Build:** `data/validation.py` with **pandera** schemas for the raw manifest, the processed manifest
  and each view: types, non-null, unique IDs, dates inside the window, categories in the taxonomy, split
  ratios within ±2% of config, the leakage checks from B7, minimum classes per split, and the
  cleaning-funnel ratio (fail if > 30% of records were removed, since that usually means a bug). CLI:
  `arxiv-mrl validate-data --stage raw|processed`. A non-zero exit fails the Airflow task.
* **Accept:** tests with deliberately broken frames, one per check.

#### B9: Automated EDA report (BBOW, Jaccard, TF-IDF, LSA/SVD reconstruction)
* **Build:** `arxiv-mrl eda` → `outputs/reports/<fp>/eda/index.md` + PNGs:
  1. class distribution per level (log scale), before/after normalization;
  2. papers per domain × split (proves the A2 fix), papers per year;
  3. token-length distributions per view;
  4. Zipf plots (B5);
  5. **category vocabulary similarity**: Jaccard similarity between category vocabularies (binary BoW
     sets) as a heatmap ordered by taxonomy. Compare it with the **DF-bonus word-count similarity**;
  6. top TF-IDF terms per group/category;
  7. **LSA analysis**: explained variance and **reconstruction RMSE vs. k** for truncated SVD of the
     TF-IDF matrix (k ∈ {32…512}). This ties the rank-k SVD reconstruction directly to the embedding-size axis;
  8. cross-list co-occurrence matrix (which categories are cross-listed together, i.e. real-world
     category proximity vs. the official taxonomy);
  9. the cleaning funnel (B1).
* **Accept:** runs on the fixture corpus in < 60 s; every figure has a caption sentence in `index.md`.

---

### Phase C: Baseline embedders (your side of axis 1)

#### C1: Embedder interface, registry, store, dimension reduction
* **Build:** `embeddings/base.py` (Protocol from §2), `registry.py` (name → class, from config),
  `store.py` (save/load `[N, max_dim]` float32 `.npy` per split + `meta.json`, memory-mapped reads),
  `reduction.py`:
  * `to_dim(X, d, strategy)` where the strategy is `prefix` (slice, for nested embedders), `pca`
    (fitted on train), `random_projection` (seeded), or `native` (train the embedder at width d).
  * Rule: nested embedders use `prefix`. For non-nested ones the benchmark runs **both** `prefix`
    (naive truncation, the baseline MRL is meant to beat) and `pca`. This makes "post-hoc compression vs.
    learned nesting" an explicit result.
  * `configs/benchmark.yaml` + strict dataclass (fixes P9):

```yaml
# configs/benchmark.yaml (proposal)
protocol: chronological            # chronological | stratified_random
dimensions: [32, 64, 128, 256, 512]
seeds: [0, 1, 2]
embedders:
  - {name: bbow_svd,      view: sparse,        params: {binary: true, ngram_range: [1,1]}}
  - {name: tf_capped_svd, view: sparse,        params: {cap: 2}}
  - {name: tfidf_svd,     view: sparse_ngrams, params: {ngram_range: [1,2], min_df: 3, max_df: 0.5, sublinear_tf: true}}
  - {name: w2v_skipgram,  view: neural,        params: {sg: 1, window: 5, epochs: 10, pooling: tfidf_weighted}}
  - {name: w2v_cbow,      view: neural,        params: {sg: 0, window: 5, epochs: 10, pooling: mean}}
  - {name: minilm,        view: raw,           params: {model: sentence-transformers/all-MiniLM-L6-v2}}
  - {name: specter2,      view: raw,           params: {model: allenai/specter2_base}}
  - {name: nomic_mrl,     view: raw,           params: {model: nomic-ai/nomic-embed-text-v1.5, nested: true}}
  - {name: bigru_fixed,   view: neural,        params: {checkpoint_experiment: baseline}}
  - {name: bigru_mrl,     view: neural,        params: {checkpoint_experiment: mrl}}
  - {name: bigru_hier,    view: neural,        params: {checkpoint_experiment: hierarchical}}
  - {name: bigru_hmrl,    view: neural,        params: {checkpoint_experiment: hierarchy_mrl}}
reductions_for_non_nested: [prefix, pca]
classifiers:
  - {name: logreg,     tier: full}
  - {name: knn_cosine, tier: full}
  - {name: hier_topdown_logreg, tier: full}
  - {name: random_forest, tier: reduced}
  - {name: xgboost,       tier: reduced}
  - {name: mlp,           tier: full}
budgets:
  reduced_tier_train_subsample: 50000   # tree models on a stratified subsample (documented)
  tuning_trials: 20
  max_cell_minutes: 60
```

* **Accept:** registry round-trip tests; the reduction tests check that `prefix` on a nested embedder
  equals slicing, and that PCA is fitted on train only.

#### C2: Sparse / statistical embedders (BBOW, TF, capped TF, TF-IDF, cosine, n-grams, LSA)
* **Build:** `embeddings/sparse.py`, sklearn `CountVectorizer`/`TfidfVectorizer` on **pre-tokenized**
  views (`analyzer=lambda x: x` or a callable producing n-grams):
  * `bbow_svd`: binary BoW → TruncatedSVD(512);
  * `tf_capped_svd`: TF counts capped at 2 (the 3-valued variant) → SVD;
  * `tfidf_svd` (**LSA**): TF-IDF with sklearn's smooth IDF, `sublinear_tf`, L2 row normalization,
    1–2-grams → TruncatedSVD(512) → re-normalize.
  * SVD components are ordered by singular value, so **prefixes are meaningful: `nested=True`**. LSA is
    a "free Matryoshka" baseline, which is one of the most interesting comparisons in the project.
  * Also keep the **raw sparse TF-IDF** (no SVD) for the retrieval reference (E3) and as a
    "d = |V|" upper-bound point with logreg.
* **Accept:** unit tests on toy docs reproduce the IDF formula values (both `smooth_idf`
  variants) and the Jaccard/cosine examples ("I feel it in the water" …).

#### C3: Neural, non-pretrained embedders (Word2Vec Skip-gram / CBOW, CNNs)
* **Build:** `embeddings/word2vec.py`: gensim Word2Vec trained on the **train** `neural` view; **skip-gram
  and CBOW**; document vector = mean or TF-IDF-weighted mean of token vectors. Two dimension strategies:
  `native` (train one model per d, which is cheap) and `pca` from 512. Not nested.
* **Optional (agree with the model owner who builds it):** `embeddings/textcnn.py`, a Kim-2014 TextCNN
  trained supervised from scratch (penultimate layer = embedding), as a non-recurrent neural baseline.
* **Accept:** a seeded test checks determinism (gensim `workers=1` in tests); the embedding store holds
  `native` and `pca` variants.

#### C4: Pretrained transformer embedders (self-attention)
* **Build:** `embeddings/transformer.py`, sentence-transformers, batch encoding with device auto-detect
  (`cpu`/`mps`/`cuda`), fp16 where available, resumable chunked encoding (write a shard per 10k docs).
  The input is the cleaned `title + [SEP] + abstract` string from the `raw` view.
  * `minilm` (384-d: 512 is **not applicable**, so that cell is NaN with the reason `max_dim<d`);
  * `specter2` (a scientific-paper encoder; **note a possible leakage caveat**: it was trained on
    citation data that may include test-period arXiv papers. State this in the report);
  * `nomic_mrl` (a pretrained model trained **with Matryoshka loss**, so `nested=True`): an external MRL
    reference point for the friend's scratch MRL.
  * These violate the encoder config's `pretrained: false` on purpose. They are **reference baselines**,
    flagged `pretrained=True` in results and plotted separately.
* **Accept:** a smoke test with a tiny model (e.g. `sentence-transformers/paraphrase-MiniLM-L3-v2`) on
  the fixture corpus, skipped when offline.

#### C5: Checkpoint adapter for the custom models
* **Build:** `embeddings/checkpoint.py` → `CheckpointEmbedder(experiment)`. It resolves the latest valid
  checkpoint for an experiment from MLflow/`outputs/`, calls the model owner's `encode`, and sets
  `nested` from the experiment's `representation`. Until real checkpoints exist, test it against a
  **mock encoder** (random projection) behind the same interface, and never report its numbers.
* **Accept:** the benchmark grid runs end-to-end on the fixture corpus with the mock checkpoint.

---

### Phase D: Classifier grid (axis 3)

#### D1: Classifier registry
* **Build:** `benchmark/classifiers.py`. Each classifier is a factory `(params, class_weights, seed) ->
  sklearn-compatible estimator` with `predict_proba`:
  * `logreg`: multinomial, `saga`/`lbfgs`, standardized input. This is the **linear probe** and the
    closest analogue to the friend's linear heads;
  * `knn_cosine`: k tuned, distance-weighted; also the bridge to retrieval quality;
  * `random_forest`: `class_weight="balanced_subsample"`;
  * `xgboost`: `hist`, `multi:softprob`, early stopping on val, `sample_weight` from B6, GPU if available;
  * `mlp`: 1 hidden layer (sklearn `MLPClassifier` or a small torch module), early stopping;
  * **the "fancy", hierarchy-aware one, `hier_topdown_logreg`**: a *local classifier per parent node*.
    Predict the group, then the archive (if any), then the category among that node's children, with
    **probability chaining** (`p(cat) = p(group)·p(cat|group)`) instead of hard routing. It makes
    hierarchy-awareness a classifier-side option for *any* embedder, so the question "is it better to put
    the hierarchy in the embedding (friend's HMRL) or in the classifier?" becomes testable.
  * Optional: `lightgbm`, `nearest_centroid` (prototype classifier, a pure test of embedding geometry).
* **Accept:** every classifier passes a shared contract test (fit/predict_proba shapes, determinism with
  a seed, handles a class missing from a tiny train set).

#### D2: Hyperparameter tuning on val
* **Build:** `benchmark/tuning.py`: Optuna with **the same trial budget for every cell** (fairness), on
  the val split, objective = category macro-F1. Small search spaces are declared in `benchmark.yaml`. The
  best params are logged. Then refit on train and evaluate on test once.
* **Accept:** tuning is reproducible with a fixed seed; the val split is never used for the final scores.

#### D3: Grid runner
* **Build:** `benchmark/grid.py` expands `embedders × dims × reductions × classifiers × seeds` into cells
  with a stable `cell_id` (hash of the spec), skipping invalid combinations with a recorded reason.
  `benchmark/runner.py` runs one cell: load embeddings → reduce → standardize → tune → fit → predict →
  metrics (E1–E4) → write `predictions/<cell_id>.parquet` (`arxiv_id, y_true, y_pred, top-5 probs`) and
  a row group in `results.parquet` → log to MLflow. It is idempotent: it skips if the cell_id is already
  completed under the same fingerprint. CLI: `arxiv-mrl bench plan|run --cell <id>|run --all|aggregate`.
* **Compute note:** XGBoost multi-class builds one tree per class per round (≈115 classes), so for
  200k×512 the `reduced` tier (subsample + d ≤ 256) is needed. Log wall-clock fit/predict time and
  peak memory per cell, since they are results too.
* **Accept:** `bench run --all` on the fixture corpus finishes in < 3 min; re-running does nothing.

---

### Phase E: Metrics, custom metrics, tracking

#### E1: Standard classification metrics (implement the `evaluation/metrics.py` stubs)
* **Build:** keep the existing signatures (the model owner depends on them) and add:
  accuracy, top-k accuracy (k=3,5), macro/micro/weighted F1, balanced accuracy, log-loss, **ECE**
  (15-bin calibration), per-class P/R/F1 + support, confusion matrices (category, and group derived from
  the predicted category), **macro-F1 per frequency bucket** (head/mid/tail from B6). Use
  `zero_division=0` and report it. Implement `hierarchical_consistency` as specified in its docstring.
* **Accept:** tests against hand-computed small examples and against `sklearn.metrics` where they overlap.

#### E2: Hierarchical metrics (`evaluation/hierarchical.py`)
* **Build:**
  * **hP / hR / hF** (Kiritchenko et al.): augment the true and predicted labels with all their
    ancestors, then compute set-based P/R/F;
  * **level-wise accuracy** (group, archive where defined, category);
  * **tree distance** `dist(y, ŷ)` = number of edges to the lowest common ancestor (0 = correct,
    1 = sibling under the same archive/group, 2 = same group via different archives, max = different
    group); also the **error-severity histogram**.
* **Accept:** tests on a hand-built 2-group taxonomy.

#### E3: Retrieval metrics (implement the `evaluation/retrieval.py` stub)
* **Build:** as specified in its docstring (held-out queries = test, corpus = train, cosine, chunked
  top-k with `torch.topk`/numpy in 4k-row blocks): P@k, R@k, MRR, mAP@k and **hierarchical nDCG@k**
  with graded relevance (3 = same category, 2 = same archive, 1 = same group, 0 = otherwise).
  * **Non-embedding retrieval:** Jaccard similarity on binary token sets,
    **DF-bonus word-count similarity** `Σ (1 + 1/df(t))` over shared tokens, and sparse TF-IDF cosine.
    Each runs as a pseudo-embedder in the retrieval table only. They give the "how much does dense
    compression lose vs. the exact sparse space" baseline.
* **Accept:** a test where random embeddings give MRR ≈ chance and duplicate docs give MRR = 1; the
  chunked result equals the brute-force result.

#### E4: Custom metrics for *our* research question (`evaluation/custom.py`)

All of them are computed per cell, or per (embedder, reduction, classifier) across d, and stored in
`results.parquet`.

1. **Taxonomy-Weighted Accuracy (TWA)**: `1 − mean(dist(y, ŷ)) / max_dist`. Accuracy with partial
   credit: a `cs.LG` paper predicted as `stat.ML` costs less than one predicted as `hep-th`. *Pattern it
   reveals:* whether hierarchy-aware models make **less severe errors at equal accuracy**.
2. **Cross-list-aware accuracy (CLA)**: correct if `ŷ ∈ {primary} ∪ secondary_categories`. The
   **ambiguity gap** `CLA − Acc` is the share of "errors" that are defensible labels. *Pattern:* whether
   small dimensions fail on the genuinely ambiguous interdisciplinary papers or on easy ones.
3. **Matryoshka Retention Curve and AURC**: `R(d) = M(d) / M(d_max)` for any metric M. **AURC** = the
   trapezoid area under R over log₂(d), normalized to [0,1]. **d₉₅** = the smallest d with R(d) ≥ 0.95.
   Comparable across nested (prefix) and non-nested (PCA/prefix) embedders. *Pattern:* how much of an
   embedder's quality lives in its first 32/64 dimensions.
4. **Headline metric: HACE (Hierarchy-Aware Compression Efficiency)** = AURC computed on **TWA**,
   multiplied by `TWA(d_max)`. A single number per (embedder, classifier) that rewards being good *and*
   staying good under compression *and* making mild errors. It is the leaderboard metric for the
   research question in `project.md`. Always show its components next to it.
5. **Taxonomy Alignment Score (TAS)**: classifier-free. Compute the class centroids of the train
   embeddings at width d, then the pairwise cosine distances between centroids, then the **Spearman ρ**
   against the pairwise taxonomy tree distances. Also the **silhouette score** with group labels vs.
   category labels. *Pattern:* whether the geometry encodes the hierarchy, and **whether that
   survives compression** (TAS vs. d). This is the most direct test of the hierarchy-aware MRL claim.
6. **Classifier Dependence Index (CDI)**: for a fixed (embedder, d):
   `(max_c M − min_c M) / max_c M` across classifiers, plus the **linear-probe gap**
   `M(xgboost or mlp) − M(logreg)`. *Pattern:* good embeddings make the classifier choice irrelevant;
   whether small MRL prefixes need non-linear classifiers (information present but not linearly
   accessible).
7. **Temporal Drift Δ**: `M(stratified_random protocol) − M(chronological protocol)` and the per-year
   accuracy within the test period. *Pattern:* which embedders age worst (vocabulary drift hits sparse
   models; pretrained models may be robust).
8. **Efficiency**: bytes per vector (`d × 4`, plus an int8-quantized variant for the top embedders),
   embedding latency per doc, classifier fit/predict time. Used for the **Pareto frontier** plot
   (macro-F1 vs. bytes).

* **Accept:** each metric has a docstring with its formula, a unit test on a toy case with a known
  answer, and an entry in `docs/04-metrics.md` (write it) explaining how to interpret it.

#### E5: Statistical significance
* **Build:** `benchmark/significance.py`:
  * **paired bootstrap 95% CIs** (1,000 resamples over test papers) for macro-F1, TWA and HACE;
  * **McNemar test** for the key pairs at each d (`bigru_hmrl` vs `bigru_mrl`, `bigru_mrl` vs `bigru_fixed`
    prefix/PCA, `bigru_hmrl` vs `tfidf_svd`);
  * across all embedders and datasets-cells: **Friedman test + Nemenyi post-hoc**, rendered as a
    **critical-difference diagram** (standard in data-mining papers, Demšar 2006);
  * seeds: report mean ± std over the 3 seeds.
* **Accept:** tests on synthetic predictions with a known effect.

#### E6: Experiment tracking with MLflow
* **Build:** `tracking/mlflow_utils.py`, `configs/tracking.yaml`.
  * An MLflow server (sqlite backend + local artifact root) in docker-compose (F2); for local-only use,
    `file:./mlruns`.
  * Experiments: `data/<fp>`, `encoder/<experiment>` (model owner), `benchmark/<fp>`.
  * Run hierarchy: **parent = embedder (+reduction)**, **child = (d, classifier, seed)**.
  * Params: the full cell spec, tuned hyperparameters, data fingerprint, git SHA, package versions.
    Tags: `pretrained`, `nested`, `supervised`, `protocol`. Metrics: all of E1–E4. Artifacts: confusion
    matrix PNG, per-class report CSV, the predictions parquet, the embedding `meta.json`.
  * Log the data pipeline too: cleaning funnel, label report, validation results.
  * `results.parquet` (long format: `cell_id, embedder, reduction, d, classifier, seed, protocol, metric,
    value, ci_low, ci_high`) is the **single source of truth for analysis**; MLflow is for browsing.
    `arxiv-mrl bench aggregate` can rebuild it from MLflow.
* **Accept:** a test with `mlflow` pointed at a temp dir; the logged run hierarchy is asserted.

---

### Phase F: Production-grade orchestration

#### F1: Three Airflow DAGs, connected by Assets
Use Airflow 3 **Assets** (data-aware scheduling) instead of manual triggering between DAGs.

1. **`arxiv_data_pipeline`** (manual or `@weekly` refresh):
   `ingest[mapped over domains]` → `merge` → `validate_raw` → `clean` → `normalize_categories` →
   `split` → `build_views[mapped over views]` → `{vocab, label_maps, class_weights}` → `tensor_cache` →
   `validate_processed` (**quality gate**) → `eda_report` → emits Asset `processed_dataset`.
2. **`arxiv_encoder_training`** (model owner fills in the bodies; you provide the skeleton):
   scheduled on `processed_dataset`; `train[mapped over the 4 experiments]` (pool `gpu`, 1 slot) → emits
   Asset `encoder_checkpoints`.
3. **`arxiv_embedding_benchmark`**: scheduled on `processed_dataset` (baselines) **and** re-runnable on
   `encoder_checkpoints`:
   `plan_grid` (returns the cell list via XCom) → `embed[mapped over embedders]` (pools: `gpu` for
   transformers, `cpu_heavy` for SVD/W2V) → `run_cell[mapped via expand over cell_ids]`
   (`max_active_tis_per_dag` limit) → `aggregate` → `significance` → `report` → notify.

Production features required in all DAGs (put them in `dags/common.py`):
* tasks call the CLI in the ML venv (keep the current isolation idea: `BashOperator` running
  `uv run --locked arxiv-mrl …`, or `@task.external_python(python=".venv/bin/python")`); only small JSON
  goes through XCom (paths, counts, cell IDs), never data;
* `retries` with `retry_exponential_backoff=True` (ingest: 5; compute: 1), `execution_timeout` per task
  type, `on_failure_callback` (log + optional Slack/e-mail webhook from an Airflow Connection);
* **idempotent tasks**: each one checks its fingerprinted output first (A3), so a cleared or re-run task
  is cheap and safe;
* `Param` JSON-schema validation for every DAG param; `max_active_runs=1` for the data DAG;
* pools `gpu` (1) and `cpu_heavy` (N cores / 2) created by `make airflow-init`;
* the MLflow URI comes from an Airflow Variable/Connection, not hard-coded;
* task docs (`doc_md`) on every task, so the UI explains the pipeline (good for the presentation).
* **Accept:** DAG integrity tests for each DAG (import, no cycles, expected task IDs, mapped tasks expand
  for the given params, pools exist), plus `airflow dags test` on the fixture corpus in CI.

#### F2: Containerized stack
* **Build:** `docker/ml.Dockerfile` (uv, locked deps), `docker-compose.yml` with `postgres` (Airflow
  metadata DB), `airflow` (api-server, scheduler, dag-processor; the `standalone` mode is fine for a
  demo), and `mlflow` (sqlite + `./mlruns` volume), with the repo mounted.
  Make targets: `up`, `down`, `logs`, `airflow-init`.
  Keep the existing non-Docker `make airflow` path working for local development on macOS.
* **Accept:** `make up` followed by a trigger runs the data DAG on the fixture corpus.

#### F3: CI extension
* **Build:** a new CI job `benchmark-smoke`: runs `preprocess → eda → bench run --all` on the fixture
  corpus with the mock checkpoint and a tiny transformer (cache the HF model), then uploads
  `outputs/reports/` as a CI artifact. Mark slow tests `@pytest.mark.slow`.

#### F4: Logging and observability
* Structured JSON logs (`utils/logging.py`) with `run_id`, `stage`, `cell_id`. Each stage ends with a
  one-line summary (rows in/out, seconds, artifact path) that Airflow shows. `arxiv-mrl status` prints
  which stages and cells are done for the current fingerprint.

---

### Phase G: Analysis and report

#### G1: Aggregation and tables
* `benchmark/aggregate.py` → pivot tables (markdown + LaTeX) for: the **n × d** table per classifier
  (macro-F1 ± CI), a HACE leaderboard, CDI per embedder, and TAS per d.

#### G2: Figures (`benchmark/report.py` → `outputs/reports/<fp>/benchmark/`)
1. Metric vs. d (log₂ x-axis) per embedder with CI bands; one panel per classifier.
2. **Retention curves** R(d) (E4.3), with nested vs. non-nested distinguished by line style.
3. Heatmap: embedder × classifier at d = 32 and d = 512.
4. **Pareto frontier**: macro-F1 vs. bytes/vector (and vs. latency).
5. **Critical-difference diagram** (E5).
6. **TAS vs. d** and the centroid-distance vs. tree-distance scatter for `bigru_hmrl` vs `bigru_mrl`.
7. Error-severity stacked bars (tree distance 0/1/2/3) per embedder at d = 64.
8. UMAP of test embeddings colored by group, at d = 32 and d = 512, for 4 key embedders.
9. Preprocessing ablation (G3 RQ6) bar chart.

#### G3: Research questions the grid is designed to answer (put them in the report)
* **RQ1:** Does hierarchy-aware MRL beat plain MRL at small d (32/64) on macro-F1, TWA and HACE? (McNemar per d.)
* **RQ2:** Is LSA's *free* nesting (SVD order) competitive with *learned* nesting (MRL)? Is PCA on a fixed
  embedding as good as MRL prefixes?
* **RQ3:** Does a better embedding make the classifier choice matter less (CDI)? Do small prefixes need
  non-linear classifiers?
* **RQ4:** Hierarchy in the embedding (HMRL + logreg) vs. hierarchy in the classifier (fixed embedding +
  `hier_topdown_logreg`): which gives lower error severity?
* **RQ5:** Which representations suffer most from temporal drift?
* **RQ6 (preprocessing ablation):** with `tfidf_svd` + `logreg` at d = 256, compare the views `raw`,
  `sparse_stem`, `sparse`, `sparse_ngrams`, ± domain stop words. Does lemmatization beat stemming here? Does preprocessing matter for neural views at all?
* **RQ7:** Are scratch models competitive with pretrained references (MiniLM, SPECTER2, nomic-MRL), and
  at which d?

#### G4: Final report
* `arxiv-mrl report` assembles `outputs/reports/<fp>/report.md` (EDA + benchmark + RQ answers placeholders
  filled from the numbers, never invented) and a notebook `notebooks/analysis.ipynb` that only reads
  `results.parquet`.

---

## 5. Topics overage matrix

| Topic                                                                                              | Where implemented | Task |
|----------------------------------------------------------------------------------------------------|---|---|
| Tokenization and delimiter rules (numbers, abbreviations, apostrophes, hyphens)                    | `data/tokenization.py` | B3 |
| Lowercasing, punctuation removal, stop-word removal                                                | `data/text_pipeline.py` | B4 |
| Standardization and correction (abbreviation expansion; spelling correction measured and rejected) | `text_pipeline.py` | B4 |
| Stemming (Porter, Snowball) vs. lemmatization with POS tags                                        | `text_pipeline.py`; ablation | B4, G3-RQ6 |
| Binary bag-of-words; dot product = shared words                                                    | `bbow_svd` embedder | C2 |
| Jaccard similarity                                                                                 | EDA heatmap + retrieval reference | B9, E3 |
| TF bag-of-words, capped 0/1/2 TF                                                                   | `tf_capped_svd` | C2 |
| Zipf's law, log-log fit, outliers                                                                  | `data/eda.py` | B5 |
| Word count with DF bonus                                                                           | retrieval reference + EDA | B9, E3 |
| TF-IDF (both IDF formulations), L2 normalization, automatic stop-word downweighting                | `tfidf_svd`, tests | C2 |
| Cosine similarity / distance                                                                       | retrieval, kNN, TAS | E3, D1, E4 |
| n-grams (and phrase detection)                                                                     | `sparse_ngrams` view, vectorizer n-grams | B4, C2 |
| LSA via truncated SVD, reconstruction RMSE                                                         | `tfidf_svd`, EDA RMSE-vs-k | C2, B9 |
| Word2Vec Skip-gram and CBOW                                                                        | `w2v_skipgram`, `w2v_cbow` | C3 |
| CNNs                                                                                               | TextCNN (optional baseline) | C3 |
| Self-attention / transformers                                                                      | MiniLM, SPECTER2, nomic-MRL; friend's attention pooling | C4 |

---

## 6. Milestones and suggested order

| Milestone | Tasks | Result you can demo |
|---|---|---|
| M0: Contract (half a day, with the model owner) | §2, B3/B4 agreement | Shared `Embedder` protocol and text views agreed |
| M1: Foundation | A1–A5 | Correct, windowed, fingerprinted data; DAG params work |
| M2: Preprocessing | B1–B9 | Cleaning funnel, views, validation gate, EDA report |
| M3: Baselines and metrics | C1–C4, E1–E3 | Sparse/W2V/transformer embeddings; standard metrics |
| M4: Grid | C5, D1–D3 | Full grid on baselines + mock checkpoint |
| M5: Insight layer | E4–E6 | Custom metrics, significance, MLflow |
| M6: Production | F1–F4 | 3 Asset-linked DAGs, docker-compose, CI smoke |
| M7: Results | G1–G4 (when the friend's checkpoints land) | Report, figures, RQ answers |

**Parallelism:** after M1, B and E1–E3 can run in parallel (different files). C2/C3/C4 are independent.
F1 can be built incrementally, adding a TaskGroup as each phase lands.

## 7. Open decisions to settle early

1. **Date window and size:** e.g. 2019–2024, 200k papers, `per_category_cap`. This sets how long tail B2 has to handle.
2. **Alias direction** for each alias pair (B2): pick one and never change it after M2.
3. **Hyphen policy** and whether the `neural` view keeps `<num>`/`<math>` placeholders (affects the model owner).
4. **Compute budget** for the reduced tier (tree models): subsample size and the d limit.
5. **Which pretrained references** to include, given the hardware (CPU-only encoding of 200k abstracts with
   MiniLM takes roughly an hour; SPECTER2 several times longer, so use GPU or cache once).
