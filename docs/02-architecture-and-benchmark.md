# Architecture & Two-Phase Benchmark Design: MRL vs. Baselines Across Dimensions

This document defines the two-phase project architecture for **Hierarchy-Aware Matryoshka Representation Learning (MRL)** on arXiv scientific papers, structuring the separation between **Encoder Representation Learning** and the downstream **$n \times d \times c$ Evaluation Matrix**.

---

## 1. System Overview

The system is decomposed into two distinct, decoupled phases:

```mermaid
flowchart TD
    subgraph DataPrep["Data Foundation (Milestone 1 - Complete)"]
        Raw["OAI-PMH Harvesting<br/>(CS, Math, Physics, etc.)"] --> Clean["Deduplication & Chronological Split"]
        Clean --> Tensors["On-Disk Tensor Cache<br/>(Token IDs, Masks, Hierarchy Labels, POS BoW)"]
    end

    subgraph Phase1["Phase 1: Encoder Representation Learning"]
        Tensors --> TrainMRL["Train Scratch BiGRU MRL<br/>(Nested sub-vector losses at 32, 64, 128, 256, 512d)"]
        Tensors --> TrainHierMRL["Train Hierarchy-Aware BiGRU MRL<br/>(MRL + Cross-Entropy + KL Taxonomy Consistency Loss)"]
        Tensors -.-> FineTuneHF["(Optional) Fine-Tune Pretrained Transformer<br/>(e.g., all-MiniLM-L6-v2 + Matryoshka heads)"]
        TrainMRL --> CkptMRL["MRL Checkpoint"]
        TrainHierMRL --> CkptHierMRL["Hierarchy MRL Checkpoint"]
    end

    subgraph Phase2["Phase 2: Downstream Evaluation Matrix (n × d × c)"]
        CkptMRL --> Encoders
        CkptHierMRL --> Encoders
        Baselines["Classical & Pretrained Baselines<br/>- BoW (CountVec + SVD)<br/>- TF-IDF (+ SVD)<br/>- Word2Vec (Averaged + SVD)<br/>- HuggingFace Zero-Shot (MiniLM/SciBERT)"] --> Encoders

        Encoders["n Embedding Models<br/>title + abstract → vector(d)"] --> DimGrid["d Dimensions<br/>[32, 64, 128, 256, 512]"]
        DimGrid --> ClfGrid["c Classifiers<br/>- Logistic Regression<br/>- k-Nearest Neighbors (kNN)<br/>- Random Forest<br/>- XGBoost"]
        ClfGrid --> Eval["Evaluation & Metrics<br/>- Macro / Micro F1<br/>- Top-1 & Top-k Accuracy<br/>- Hierarchical Path Consistency<br/>- Retrieval MRR@10"]
        Eval --> Matrix["n × d × c Benchmark Results<br/>(Interactive Comparison Matrix & Violin Plots)"]
    end
```

---

## 2. Phase 1: Deep Representation Learning (Encoder Training)

### 2.1 Model Architecture: Scratch Encoder with Matryoshka Projections
Two interchangeable encoders share the contract `(token_ids, attention_mask) -> [B, 512]`. Each experiment names its encoder with `model_config`: the four base experiments use `configs/model.yaml` (BiGRU) and the `<experiment>_transformer` twins use `configs/model_transformer.yaml`. Neither uses pretrained weights.

- **Embedding Layer**: Vocabulary size $V \approx 30{,}000$, padding index 0, embedding dimension $E = 128$ (BiGRU) or $E = 256$ (Transformer).
- **BiGRU encoder** (`bigru_attention`): Bidirectional GRU (1 layer, hidden size $H = 256$, concatenated output $2H = 512$).
- **Transformer encoder** (`transformer`): 4 pre-norm blocks with $d_\text{model} = 256$ and 4 heads. Each block has RMSNorm, multi-head self-attention with rotary position embeddings (RoPE, no learned position table), and a SwiGLU feed-forward layer (width about $\tfrac{8}{3} d_\text{model}$), with no biases. Output is a final RMSNorm, then the same attention pooling and a linear projection to 512.
- **Masked Additive Attention Pooling**:
  $$\alpha_t = \frac{\exp(w^\top \tanh(W h_t))}{\sum_{j=1}^T \exp(w^\top \tanh(W h_j))}, \quad e_{\text{full}} = \sum_{t=1}^T \alpha_t h_t \in \mathbb{R}^{512}$$
- **MRL Prefix Slicing**:
  For active dimensions $d \in \mathcal{D} = \{32, 64, 128, 256, 512\}$, the prefix vector is a memory view:
  $$e^{(d)} = e_{\text{full}}[:d] \in \mathbb{R}^d$$

### 2.2 Hierarchy-Aware Loss Formulation
For each active dimension $d$, the classification loss combines level-specific cross entropy and a taxonomy consistency term:

$$\mathcal{L} = \frac{1}{\sum_{d} w_d} \sum_{d \in \mathcal{D}} w_d \left( \sum_{l \in \{\text{group}, \text{archive}, \text{category}\}} \lambda_l \cdot \text{CE}(z_l^{(d)}, y_l; W_l) + \lambda_{\text{hier}} \cdot \mathcal{L}_{\text{hier}}^{(d)} \right)$$

Where the **Hierarchy Consistency Term** aligns the fine-grained category distribution projected through the taxonomy projection matrix $M \in \{0, 1\}^{C_{\text{cat}} \times C_{\text{grp}}}$ with direct group predictions:
$$\hat{p}_{\text{grp} \leftarrow \text{cat}}^{(d)} = \text{softmax}(z_{\text{cat}}^{(d)}) \cdot M$$
$$\mathcal{L}_{\text{hier}}^{(d)} = D_{\text{KL}}\left(\hat{p}_{\text{grp} \leftarrow \text{cat}}^{(d)} \,\parallel\, \text{softmax}(z_{\text{grp}}^{(d)})\right)$$

---

## 3. Phase 2: The $n \times d \times c$ Evaluation Matrix

In Phase 2, we compare the representations produced across multiple dimensionalities against both classical feature baselines and modern transformer embeddings.

### 3.1 Dimensions of the Grid

| Axis | Symbol | Options | Description |
|---|---|---|---|
| **Embedding Models** | $n$ | **6 models** | 1. BoW + SVD<br/>2. TF-IDF + SVD<br/>3. Word2Vec (avg tokens + SVD)<br/>4. Pretrained Transformer (`all-MiniLM-L6-v2`)<br/>5. Scratch BiGRU MRL (Ours)<br/>6. Scratch Hierarchy-Aware BiGRU MRL (Ours) |
| **Dimensions** | $d$ | **5 dimensions** | `[32, 64, 128, 256, 512]` |
| **Classifiers** | $c$ | **4 classifiers** | 1. Logistic Regression (`lbfgs` / `saga`)<br/>2. $k$-Nearest Neighbors ($k=5$ cosine / euclidean)<br/>3. Random Forest (100 estimators)<br/>4. XGBoost / HistGradientBoosting |

**Total experiments evaluated**: $6 \times 5 \times 4 = 120$ experimental configurations.

### 3.2 Evaluation Metrics
For every $(n, d, c)$ cell, the following metrics are recorded on the held-out test split (780 papers):
1. **Category Macro-F1 & Micro-F1**: Granular classification performance across all arXiv categories.
2. **Top-1 & Top-3 Accuracy**: Exact and top-$k$ category match.
3. **Group Accuracy**: Coarse-grained group level accuracy.
4. **Hierarchical Consistency**: Fraction of (predicted group, predicted category) tuples that form a legitimate branch in `taxonomy.json`.
5. **Inference Latency & Embedding Size**: Microseconds per paper and storage footprint in bytes.
6. **Retrieval MRR@10**: Mean Reciprocal Rank on primary category retrieval.

---

## 4. Airflow Orchestration Architecture

To keep data harvesting, long-running neural network training, and downstream benchmarking isolated and modular, the pipeline is separated into **three dedicated Airflow DAGs** connected via **Airflow 3 Assets** (data-aware scheduling):

```mermaid
flowchart TD
    subgraph DAG1["DAG 1: arxiv_data_pipeline (Harvest, Preprocessing & Quality Gates)"]
        Ingest["ingest (dynamically mapped per domain)"]
        Merge["merge_manifests"]
        ValRaw["validate_raw (Pandera RawManifestSchema)"]
        Clean["clean_records (HTML/LaTeX/Regex cleaning funnel)"]
        Dedup["deduplicate (2-pass canonical ID & text hash)"]
        Split["chronological_split (per-domain 80/10/10 date split)"]
        
        subgraph ParallelPrep["Parallel Feature & Metadata Extraction"]
            FitVocab["fit_vocabulary (train split only)"]
            FitLabels["fit_label_maps (group/archive/category)"]
            FitWeights["compute_class_weights (effective_number/inv_freq)"]
            BuildViews["build_views (raw, neural, sparse, ngrams, stem)"]
        end
        
        Tensors["cache_tensors (token_ids, masks, labels, POS BoW)"]
        ValProc["validate_processed (Pandera ProcessedManifestSchema)"]
        EDA["generate_eda_report (9 publication figures & markdown)"]
        EmitData["emit Asset('arxiv://processed_dataset')"]

        Ingest --> Merge --> ValRaw --> Clean --> Dedup --> Split
        Split --> FitVocab --> Tensors
        Split --> FitLabels --> Tensors
        Split --> FitWeights --> Tensors
        Split --> BuildViews --> Tensors
        Tensors --> ValProc --> EDA --> EmitData
    end

    subgraph DAG2["DAG 2: arxiv_encoder_training (Neural Representation Learning)"]
        AssetData["Asset('arxiv://processed_dataset')"]
        Train["train (baseline, mrl, hierarchical, hierarchy_mrl)"]
        EmitCkpt["emit Asset('arxiv://encoder_checkpoints')"]
        AssetData --> Train --> EmitCkpt
    end

    subgraph DAG3["DAG 3: arxiv_embedding_benchmark (Inference & Classifier Grid)"]
        AssetCkpt["Asset('arxiv://encoder_checkpoints')"]
        Plan["plan_grid"]
        Embed["TaskGroup: generate_embeddings<br/>(baselines + encoders)"]
        Eval["evaluate_grid (classifiers)"]
        Agg["aggregate_results"]
        Signif["statistical_significance (Friedman/Nemenyi)"]
        Report["generate_report"]
        AssetCkpt --> Plan --> Embed --> Eval --> Agg --> Signif --> Report
    end

    EmitData -.-> AssetData
    EmitCkpt -.-> AssetCkpt
```

### 4.1 DAG 1: `arxiv_data_pipeline`
- **Schedule**: On-demand / scheduled dataset refresh (`@weekly`).
- **Pipeline Stages**:
  1. `ingest`: Harvests papers with date windowing (`date_window: {from: "2019-01-01", until: "2024-12-31"}`) and per-category caps, dynamically mapped across domains (`cs`, `math`, `physics`, `stat`, `eess`, `q-bio`, `q-fin`, `econ`).
  2. `merge_manifests`: Combines individual domain manifests and writes `data/raw/manifest.jsonl`.
  3. `validate_raw`: Quality gate checking raw JSONL records against Pandera `RawManifestSchema`.
  4. `clean_records`: Applies cleaning rules (HTML unescaping, LaTeX placeholders, entity replacements, abstract length & non-English filtering) and produces `cleaning_report.json`.
  5. `deduplicate`: Deterministic 2-pass deduplication (Pass 1: earliest canonical ID; Pass 2: normalized text SHA-256 hash).
  6. `chronological_split`: Per-domain chronological 80/10/10 split with date tie preservation, preventing cross-domain temporal skew and data leakage.
  7. `Parallel Feature Extraction`:
     - `fit_vocabulary`: Builds vocabulary strictly on the train split (`vocabulary.txt`).
     - `fit_label_maps`: Maps taxonomy groups, archives, and categories (`label_maps.json`).
     - `compute_class_weights`: Computes hierarchical class weights via Effective Number of Samples ($\beta=0.999$) (`class_weights.json`).
     - `build_views`: Tokenizes and generates 5 specialized text views (`raw`, `neural`, `sparse`, `sparse_ngrams`, `sparse_stem`) saved as Parquet artifacts.
  8. `cache_tensors`: Tokenizes and pre-caches `[T]` token IDs, attention masks, hierarchical class targets, and POS bag-of-words vectors (`.pt` files) into `data/processed/tensors/{train,val,test}/`.
  9. `validate_processed`: Quality gate validating the processed split manifest and label distributions via Pandera `ProcessedManifestSchema`.
  10. `generate_eda_report`: Automatically compiles 9 publication-grade diagnostic plots (Zipf fit, LSA reconstruction, Jaccard vs. DF-bonus, cleaning funnel, etc.) and an interactive Markdown report at `outputs/reports/<fp>/eda/index.md`.
  11. `emit_dataset_asset`: Emits Airflow 3 `Asset("arxiv://processed_dataset")`.

### 4.2 DAG 2: `arxiv_encoder_training`
- **Schedule**: Event-driven on `Asset("arxiv://processed_dataset")`.
- **Purpose**: Trains the representation learning encoders (fixed baseline, MRL, hierarchical, and hierarchy-aware MRL) using PyTorch Lightning + MLflow, saving model weights and emitting `Asset("arxiv://encoder_checkpoints")`.

### 4.3 DAG 3: `arxiv_embedding_benchmark`
- **Schedule**: Event-driven on `Asset("arxiv://encoder_checkpoints")` or manually triggered for static baselines.
- **Purpose**:
  1. Resolves the benchmark evaluation matrix (`plan_grid`).
  2. Computes and caches embedding vectors across dimension slices ($d \in \{32, 64, 128, 256, 512\}$) for both baseline (TF-IDF, SVD, Word2Vec) and neural models.
  3. Fits downstream classifiers ($c$) on train embeddings, tunes hyperparameters on val, and evaluates on test.
  4. Runs Friedman test and Nemenyi post-hoc statistical significance tests.
  5. Generates publication-ready Markdown comparison tables (`outputs/reports/...`) and visualization charts.

---

## 5. Dataset Storage & Artifact Layout

```text
data/
├── raw/
│   ├── manifest.jsonl                  # Combined raw records index
│   ├── provenance.json                 # Harvest parameters and timestamp
│   ├── pages/<md5>.xml                 # Content-addressed XML pages
│   └── records/<domain>/<id>.json      # Domain-scoped raw record JSON files
├── interim/
│   ├── abbreviations.json              # Domain abbreviation expansion rules
│   ├── legacy_categories.json          # Historical arXiv category remappings
│   └── taxonomy.json                   # Official hierarchical taxonomy (161 nodes)
└── processed/
    ├── cleaning_report.json            # Cleaning funnel statistics and record counts
    ├── manifest.jsonl                  # Split and enriched record manifest
    ├── manifest.pkl                    # Fast binary dataframe cache
    ├── splits.parquet                  # Split assignments (arxiv_id, split_chrono, split_random)
    ├── vocabulary.txt                  # Vocabulary fitted strictly on train split
    ├── label_maps.json                 # Group, archive, and category integer mappings
    ├── class_weights.json              # Hierarchy-level loss weights
    ├── stopwords_domain.txt            # Corpus-derived domain stopwords
    ├── views/                          # Specialized text views (Parquet)
    │   ├── raw/{train,val,test}.parquet
    │   ├── neural/{train,val,test}.parquet
    │   ├── sparse/{train,val,test}.parquet
    │   ├── sparse_ngrams/{train,val,test}.parquet
    │   └── sparse_stem/{train,val,test}.parquet
    └── tensors/                        # Fast PyTorch training tensors
        ├── train/<idx>.pt
        ├── val/<idx>.pt
        └── test/<idx>.pt
```

---

## 6. CLI Commands

The pipeline includes a unified CLI (`arxiv-mrl`):
- `arxiv-mrl collect [--step harvest|clean|manifest|all] [--domain <dom>] [--target-papers <N>]`: Granular OAI-PMH harvesting.
- `arxiv-mrl preprocess [--step clean|dedup|split|vocab|labels|weights|views|tensors|all]`: Modular preprocessing execution.
- `arxiv-mrl validate-data --stage {raw,processed}`: Quality gate validation of schemas and class distributions.
- `arxiv-mrl eda`: Automated 9-figure corpus diagnostics and Markdown report generation.

---

## 7. Implementation Roadmap

### Milestone 1: Data Pipeline & Foundation (Complete)
- [x] Issue 1.1: Resumable arXiv OAI-PMH collector with multi-domain fan-out.
- [x] Issue 1.2: Official arXiv taxonomy artifact (`data/interim/taxonomy.json`, 161 nodes).
- [x] Issue 1.3: Preprocessing, deduplication, chronological splits, vocabulary, and label maps.
- [x] Issue 1.4: `PaperDataset`, `collate_fn`, on-disk tensor caching, POS tag distribution.
- [x] Foundation Fixes (A1–A5): Date-windowed (2019–2024) quota harvesting, fingerprinted cache invalidation (`data/fingerprint.py`), isolated fixture corpus (`tests/fixtures/mini_corpus.jsonl`), and decoupled Airflow 3 Asset architecture.

### Milestone 2: Advanced Preprocessing & Diagnostics (Phase B - Complete)
- [x] Issue B1: Data cleaning module with cleaning funnel report (`src/arxiv_mrl/data/cleaning.py`).
- [x] Issue B2: Pandera schema validation gates for raw and processed stages (`src/arxiv_mrl/data/validation.py`).
- [x] Issue B3: Rule-based tokenizer with delimiter & compound handling (`src/arxiv_mrl/data/tokenization.py`).
- [x] Issue B4: Multi-view text normalization pipelines (`raw`, `neural`, `sparse`, `sparse_ngrams`, `sparse_stem`) (`src/arxiv_mrl/data/text_pipeline.py`).
- [x] Issue B5: Vocabulary statistics & Zipf analysis (`src/arxiv_mrl/data/eda.py`).
- [x] Issue B6: Category normalization and legacy alias mapping (`src/arxiv_mrl/data/categories.py`).
- [x] Issue B7: Stratified & domain-balanced chronological splitting (`src/arxiv_mrl/data/preprocessing.py`).
- [x] Issue B8: Class imbalance weights via Effective Number of Samples (`src/arxiv_mrl/data/class_weights.py`).
- [x] Issue B9: Automated 9-figure EDA report generation (`src/arxiv_mrl/data/eda.py`).

### Milestone 3: Encoder & MRL Training (Issues 2.1 – 2.5)
- [ ] Issue 2.1: `BiGRUAttentionEncoder` with masked additive attention pooling (`src/arxiv_mrl/models/encoder.py`).
- [ ] Issue 2.2: Per-dimension, per-level classification heads (`src/arxiv_mrl/models/classification_heads.py`).
- [ ] Issue 2.3: `PaperClassifier` MRL forward pass with prefix views (`src/arxiv_mrl/models/mrl.py`).
- [ ] Issue 2.4: `ClassificationLoss` with taxonomy KL divergence & class imbalance weighting (`src/arxiv_mrl/training/losses.py`).
- [ ] Issue 2.5: PyTorch Lightning `Trainer.fit()` module + dual MLflow & TensorBoard tracking (`src/arxiv_mrl/training/trainer.py`).

### Milestone 4: Downstream Benchmark & Evaluation Grid (Issues 3.1 – 3.4 + Phase 2 Matrix)
- [ ] Issue 3.1 & 3.2: Classification, hierarchical consistency, and chunked retrieval metrics.
- [x] Baseline Encoders Module: `Embedder` interface with BoW+SVD, TF-IDF+SVD, Word2Vec and HuggingFace MiniLM (`src/arxiv_mrl/embeddings/`); `evaluate()` scores them and the neural checkpoints at d ∈ {32, 64, 128, 256, 384, 512} (`make evaluate EMBEDDER=...`).
- [ ] Benchmark Runner: Grid execution script (`src/arxiv_mrl/evaluation/benchmark.py`) computing the $n \times d \times c$ matrix.
- [ ] Issue 3.3 & 3.4: Comparison script emitting markdown tables and violin plots.
