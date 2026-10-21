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

        Encoders["n Embedding Models<br/>title + abstract → vector(d)"] --> DimGrid["d Dimensions<br/>[32, 64, 128, 256, 384, 512]"]
        DimGrid --> ClfGrid["c Classifiers<br/>- Logistic Regression<br/>- k-Nearest Neighbors (kNN)<br/>- Random Forest<br/>- XGBoost"]
        ClfGrid --> Eval["Evaluation & Metrics<br/>- Macro / Micro F1<br/>- Top-1 & Top-k Accuracy<br/>- Hierarchical Path Consistency<br/>- Retrieval MRR@10"]
        Eval --> Matrix["n × d × c Benchmark Results<br/>(Interactive Comparison Matrix & Violin Plots)"]
    end
```

---

## 2. Phase 1: Deep Representation Learning (Encoder Training)

### 2.1 Model Architecture: BiGRU-Attention with Matryoshka Projections
- **Embedding Layer**: Vocabulary size $V \approx 30{,}000$, embedding dimension $E = 128$, padding index 0.
- **Encoder**: Bidirectional GRU (2 layers, hidden size $H = 256$, concatenated output $2H = 512$).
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
| **Dimensions** | $d$ | **6 dimensions** | `[32, 64, 128, 256, 384, 512]` |
| **Classifiers** | $c$ | **4 classifiers** | 1. Logistic Regression (`lbfgs` / `saga`)<br/>2. $k$-Nearest Neighbors ($k=5$ cosine / euclidean)<br/>3. Random Forest (100 estimators)<br/>4. XGBoost / HistGradientBoosting |

**Total experiments evaluated**: $6 \times 6 \times 4 = 144$ experimental configurations.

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

To keep long-running neural network training isolated from rapid downstream benchmarking and reproduction, the pipeline is separated into two dedicated Airflow DAGs:

```mermaid
flowchart LR
    subgraph DAG1["DAG 1: arxiv_mrl_pipeline (Data & Encoder Training)"]
        Ingest["TaskGroup: ingest<br/>Fan-out domain harvest<br/>(cs, math, physics)"]
        Merge["merge_manifests"]
        Prep["TaskGroup: preprocessing<br/>dedup -> split -> vocab -> labels -> tensors"]
        TrainMRL["train_mrl_encoder"]
        TrainHier["train_hierarchy_mrl_encoder"]
        Ingest --> Merge --> Prep --> TrainMRL --> TrainHier
    end

    subgraph DAG2["DAG 2: arxiv_mrl_benchmark (Inference & Classifier Grid)"]
        GenEmbed["TaskGroup: generate_embeddings<br/>n encoders x d dims"]
        RunClf["TaskGroup: train_and_eval_classifiers<br/>c classifiers over (n, d) features"]
        Aggregate["aggregate_benchmark_results<br/>outputs/results/benchmark_matrix.json<br/>outputs/results/comparison.md"]
        GenEmbed --> RunClf --> Aggregate
    end

    DAG1 -.->|"Triggers on Checkpoint Ready<br/>(TriggerDagRunOperator or Dataset)"| DAG2
```

### 4.1 DAG 1: `arxiv_mrl_pipeline`
- **Schedule**: On-demand / scheduled dataset refresh.
- **Purpose**: Harvests papers, performs deterministic 2-pass dedup and 80/10/10 chronological splits, builds tensor caches, and trains the representation learning encoders via PyTorch Lightning + MLflow.

### 4.2 DAG 2: `arxiv_mrl_benchmark`
- **Schedule**: Triggered after DAG 1 completes or manually executed with any pre-existing checkpoints.
- **Purpose**:
  1. Computes / caches embedding vectors for train/val/test splits for each model $n$ at dimension $d$.
  2. Fits downstream classifiers $c$ on train embeddings, tunes hyperparameters on val.
  3. Evaluates on test embeddings, computing full classification and hierarchy metrics.
  4. Generates publication-ready Markdown tables (`outputs/results/comparison.md`) and violin plots (`outputs/results/eda/`).

---

## 5. Implementation Roadmap

### Milestone 1: Data Pipeline (Complete)
- [x] Issue 1.1: Resumable arXiv OAI-PMH collector with multi-domain fan-out.
- [x] Issue 1.2: Official arXiv taxonomy artifact (`data/interim/taxonomy.json`, 161 nodes).
- [x] Issue 1.3: Preprocessing, deduplication, chronological splits, vocabulary, and label maps.
- [x] Issue 1.4: `PaperDataset`, `collate_fn`, on-disk tensor caching, POS tag distribution.

### Milestone 2: Encoder & MRL Training (Issues 2.1 – 2.5)
- [ ] Issue 2.1: `BiGRUAttentionEncoder` with masked additive attention pooling (`src/arxiv_mrl/models/encoder.py`).
- [ ] Issue 2.2: Per-dimension, per-level classification heads (`src/arxiv_mrl/models/classification_heads.py`).
- [ ] Issue 2.3: `PaperClassifier` MRL forward pass with prefix views (`src/arxiv_mrl/models/mrl.py`).
- [ ] Issue 2.4: `ClassificationLoss` with taxonomy KL divergence & class imbalance weighting (`src/arxiv_mrl/training/losses.py`).
- [ ] Issue 2.5: PyTorch Lightning `Trainer.fit()` module + dual MLflow & TensorBoard tracking (`src/arxiv_mrl/training/trainer.py`).

### Milestone 3: Downstream Benchmark & Evaluation Grid (Issues 3.1 – 3.4 + Phase 2 Matrix)
- [ ] Issue 3.1 & 3.2: Classification, hierarchical consistency, and chunked retrieval metrics.
- [ ] Baseline Encoders Module: `BoWEncoder`, `TFIDFEncoder`, `Word2VecEncoder`, `HuggingFaceEncoder` (`src/arxiv_mrl/embeddings/`).
- [ ] Benchmark Runner: Grid execution script (`src/arxiv_mrl/evaluation/benchmark.py`) computing the $n \times d \times c$ matrix.
- [ ] Issue 3.3 & 3.4: Comparison script emitting markdown tables and violin plots.
