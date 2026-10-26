# Issue 3.3: Embedding extraction, `evaluate()` orchestrator and MLflow tracking

## Goal

Every model in the n x d x c grid (BoW+SVD, TF-IDF+SVD, Word2Vec, HuggingFace MiniLM, BiGRU MRL,
BiGRU Hierarchy-MRL) produces `d`-dimensional embeddings for `d in {32, 64, 128, 256, 384, 512}`
and is scored by one pipeline into an identical `metrics.json`, also logged to MLflow.

## Decisions

- Scope: all four baseline embedders are implemented here (overlaps doc 03, item C2).
- Baselines have no trained heads: a per-level, per-width `LogisticRegression` linear probe
  fitted on train `embeddings[:, :d]` provides predictions.
- Width 384: new `evaluation.dimensions` config. Neural models have trained heads only at
  `[32, 64, 128, 256, 512]`; at 384 they use the probe. `metrics.json` records
  `classifier: "head" | "probe"` per width.
- Output: `outputs/results/<experiment>/metrics.json` (standard location) plus the existing
  per-run copy under the checkpoint run dir for neural models. `schema_version` becomes 2 and
  gains `model_family` and `classifier`.

## Components

1. `src/arxiv_mrl/embeddings/`
   - `base.py`: `Embedder` protocol (`name`, `dim`, `fit(train_texts)`, `encode(texts) -> ndarray[N, D]`).
   - `registry.py`: name -> class (`bow_svd`, `tfidf_svd`, `w2v`, `minilm`, `bigru_mrl`).
   - `sparse.py`: `CountVectorizer`/`TfidfVectorizer` + `TruncatedSVD(512)`, fitted on train only.
   - `word2vec.py`: gensim, mean-pooled tokens, trained directly at 512-d (SVD cannot increase width).
   - `huggingface.py`: `sentence-transformers` `all-MiniLM-L6-v2` (native 384). Widths above the
     native size are skipped, never padded.
   - `neural.py`: `NeuralCheckpointEmbedder` using `PaperLightningModule.load_from_checkpoint`
     (hyperparameter saving / `on_load_checkpoint` plumbing added to the module); exposes the
     512-d embedding and trained heads.
   - Embeddings are L2-normalised and written as `.npy` artifacts under `outputs/embeddings/<name>/` (no read-back cache).
2. `evaluation/evaluator.py`: `evaluate()` takes an experiment or embedder name, extracts train and
   test embeddings, slices `[:d]` per width, obtains predictions (head or probe), and computes
   `classification_metrics` (Macro-F1, Micro-F1, Top-1, Top-3), `hierarchical_consistency`,
   `retrieval_metrics` and the existing clustering metrics.
3. `evaluation/tracking.py`: flattens metrics to `test/d{d}/{metric}`, calls `mlflow.log_metrics`
   once in experiment `arxiv-mrl`, attaches `metrics.json` as an artifact. Skipped with
   an info log when mlflow is not installed.

## Tests (`make check` must pass)

- Synthetic embedder: shapes and the prefix property (width `d` equals the first `d` columns).
- Head path vs probe path; `metrics.json` schema and values on the mini-corpus fixture.
- MLflow call against a local file store; HuggingFace embedder with a stubbed model (no network).

## Risks

- Large scope (bundles C2); implementation is split into independently landing tasks.
- Embedders with native dim < 512 report fewer widths rather than fake ones.
