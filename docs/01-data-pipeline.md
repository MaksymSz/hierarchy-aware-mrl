# Data Ingestion, Cleaning, and Preprocessing Pipeline

This document describes the end-to-end data pipeline for the `hierarchy-aware-mrl` project: from raw OAI-PMH harvesting from arXiv to text normalization, deduplication, taxonomy mapping, splitting, and token caching.

---

## 1. High-Level Pipeline Architecture

```mermaid
flowchart TD
    subgraph S1["1. Data Ingestion (ArxivCollector)"]
        OAI["arXiv OAI-PMH API<br/>(/oai?verb=ListRecords)"] -->|"XML Stream (1 req/s)"| Fetch["HTTP Fetcher & Retries<br/>(Backoff on 503)"]
        Fetch -->|"Raw XML"| PageCache["Content-Addressed Cache<br/>data/raw/pages/&lt;md5&gt;.xml"]
        Fetch --> XMLParse["XML Parser<br/>(ElementTree)"]
        XMLParse --> Extract["Field Extraction<br/>id, title, abstract, created, categories"]
        XMLParse -->|"Next Token"| ResumpToken["Checkpoint Token<br/>data/raw/resumption_token.txt"]
    end

    subgraph S2["2. Ingest-Time Cleaning & Storage"]
        Extract --> Clean["Text Cleaning<br/>- Unicode NFKC ligature normalization<br/>- Whitespace collapse & trim"]
        Clean --> CanonID["ID Canonicalization<br/>Strip version suffix (vN)"]
        CanonID --> SkipCheck{"Already exists in<br/>records/ or manifest?"}
        SkipCheck -- Yes --> Skip["Skip (Idempotent)"]
        SkipCheck -- No --> RecSave["Save JSON Record<br/>data/raw/records/&lt;id&gt;.json"]
        RecSave --> Manifest["Append to Manifest<br/>data/raw/manifest.jsonl"]
        RecSave --> Prov["Update Provenance<br/>data/raw/provenance.json"]
    end

    subgraph S3["3. Taxonomy Resolution"]
        TaxonomyJSON["Official arXiv Taxonomy<br/>data/interim/taxonomy.json"] --> TaxResolver["Taxonomy Graph<br/>Group -> Archive -> Category"]
    end

    subgraph S4["4. Preprocessing & Splitting"]
        Manifest --> Dedup1["Deduplication Pass 1<br/>Group by canonical ID (earliest date)"]
        Dedup1 --> Dedup2["Deduplication Pass 2<br/>Hash(clean(title + abstract))"]
        Dedup2 --> ChronoSplit["Chronological Split (80/10/10)<br/>Date ties kept together"]
        ChronoSplit --> VocabFit["Fit Vocabulary on Train Only<br/>min_token_frequency threshold"]
        ChronoSplit --> LabelMaps["Fit Hierarchy Label Maps<br/>Group / Archive / Category"]
        TaxResolver -.-> LabelMaps
    end

    subgraph S5["5. Dataset Encoding & Tensor Caching"]
        VocabFit --> Tokenize["Tokenize & Pad / Truncate<br/>max_tokens=512"]
        LabelMaps --> EncTargets["Encode Target Indices & Missing-Level Masks"]
        ChronoSplit --> POSFeat["Extract POS Distribution (POS BoW)<br/>Syntactic feature extraction"]
        Tokenize --> TensorCache["On-Disk Tensor Cache<br/>data/processed/tensors/&lt;split&gt;/&lt;idx&gt;.pt"]
        EncTargets --> TensorCache
        POSFeat --> TensorCache
    end
```

---

## 2. Phase 1: Ingestion & Harvesting (`ArxivCollector`)

Implementation: [`src/arxiv_mrl/data/collector.py`](file:///Users/podgorskip/AGH/advanced-data-mining/hierarchy-aware-mrl/src/arxiv_mrl/data/collector.py)

### 2.1 Protocol & Endpoint
- **Protocol**: Open Archives Initiative Protocol for Metadata Harvesting (OAI-PMH v2.0).
- **Target URL**: Configured via `configs/data.yaml` (`https://oaipmh.arxiv.org/oai`).
- **Initial Query**:
  ```http
  GET /oai?verb=ListRecords&metadataPrefix=arXiv HTTP/1.1
  User-Agent: arxiv-mrl/0.1.0 (academic research; OAI-PMH harvesting)
  ```
- **Resumption Query**:
  ```http
  GET /oai?verb=ListRecords&resumptionToken=<token> HTTP/1.1
  ```

### 2.2 Rate Limiting & Resilience
- **Polite Crawling**: Enforces a minimum interval of 1.0 second between consecutive requests (`time.monotonic()` tracking), abiding by arXiv's robot policy.
- **HTTP 503 & `Retry-After` Handling**: arXiv OAI-PMH issues HTTP 503 when generating large resumption slices. The collector checks the `Retry-After` header and sleeps accordingly before retrying with exponential backoff (up to 5 attempts).
- **Transient Network Errors**: Catches `URLError`, `TimeoutError`, and `OSError` with progressive retries.

### 2.3 Resumption Checkpointing
- When an OAI response contains a `<resumptionToken>` element, its value is persisted immediately to:
  `data/raw/resumption_token.txt`
- On startup, `ArxivCollector.collect()` checks if `resumption_token.txt` exists. If present, it resumes harvesting from that token without re-fetching previously ingested pages.
- When all records from the OAI stream are exhausted (token is empty or absent), the checkpoint file is automatically removed.
- If the server reports `<error code="badResumptionToken">` (e.g. token expired), the collector removes the invalid token and gracefully restarts from the beginning.

### 2.4 Content-Addressed Page Storage
- Every raw XML payload received is hashed using MD5.
- The raw payload is saved to:
  `data/raw/pages/<md5_hash>.xml`
- This ensures offline reproducibility and avoids re-downloading previously retrieved XML batches.

---

## 3. Data Cleaning & Normalization

### 3.1 Text Normalization Rules
Both titles and abstracts undergo deterministic normalization at ingest time:

```python
import re
import unicodedata


def clean_text(text: str) -> str:
    """Normalize unicode ligatures and collapse whitespace."""
    # 1. NFKC decomposition/composition converts compatibility characters
    # e.g., ligatures: 'ﬁ' -> 'fi', 'ﬂ' -> 'fl', full-width characters -> ASCII
    normalized = unicodedata.normalize("NFKC", text)
    # 2. Collapse internal tabs, newlines, and multi-spaces into single space
    return re.sub(r"\s+", " ", normalized).strip()
```

| Issue | Raw Example | Cleaned Output | Rationale |
|---|---|---|---|
| **Unicode Ligatures** | `\ufb01rst` (`ﬁrst`) | `first` | Prevents vocabulary fragmentation between ligature and non-ligature forms. |
| **Multiline Whitespace** | `"Deep\n Learning\t\tModels "` | `"Deep Learning Models"` | Normalizes token boundaries and prevents artificial newline tokens. |
| **Leading/Trailing Padding** | `" Abstract text. "` | `"Abstract text."` | Clean string representation for hashing and tokenization. |

### 3.2 Canonical arXiv ID Normalization
arXiv paper identifiers frequently contain version suffixes (e.g., `2301.12345v1`, `2301.12345v3`):

```python
def canonicalize_arxiv_id(arxiv_id: str) -> str:
    """Strip version suffix from arXiv ID (e.g. 2301.12345v3 -> 2301.12345)."""
    return re.sub(r"v\d+$", "", arxiv_id.strip())
```
- Modern format: `2301.12345v2` &rarr; `2301.12345`
- Legacy format: `adap-org/9710003` &rarr; `adap-org/9710003` (or `math/0211123v1` &rarr; `math/0211123`)

### 3.3 Categories & Taxonomy Extraction
- arXiv OAI returns categories as a space-delimited string (e.g., `<categories>cs.LG cs.AI math.ST</categories>`).
- The collector extracts all categories into a sequence:
  - `primary_category`: the first category (`categories[0]`). In arXiv convention, the first listed category is always the primary assignment.
  - `categories`: tuple of all listed categories (preserving cross-lists for multi-label or evaluation tasks).

### 3.4 Temporal Field Extraction
- The collector extracts the paper's original creation date from `<created>YYYY-MM-DD</created>`.
- If `<created>` is absent, it falls back to the record header datestamp (`<datestamp>`).
- Parsed into an immutable `datetime.date` object representing original submission (not subsequent updates).

---

## 4. Storage & Artifact Contracts

```
data/raw/
├── manifest.jsonl             # Streaming line-delimited JSON index of all harvested papers
├── provenance.json            # Run metadata, source URL, timestamp, total record count
├── resumption_token.txt       # Active resumption token checkpoint (deleted upon completion)
├── pages/
│   └── <md5_hash>.xml         # Full OAI-PMH XML response payload per page
└── records/
    ├── <canonical_id>.json    # Individual serialized PaperRecord
    └── ...
```

### 4.1 Record Artifact (`data/raw/records/<canonical_id>.json`)
Each record is saved using `dataclasses.asdict(paper)`:

```json
{
  "arxiv_id": "2301.00001v2",
  "title": "Sample Paper One with ligature: file",
  "abstract": "This is a test abstract with multiple lines.",
  "submitted_at": "2023-01-01",
  "primary_category": "cs.LG",
  "categories": [
    "cs.LG",
    "cs.AI",
    "math.ST"
  ]
}
```

### 4.2 Raw Manifest (`data/raw/manifest.jsonl`)
Lines are appended and flushed immediately as each record is processed:

```json
{"arxiv_id": "2301.00001v2", "primary_category": "cs.LG", "categories": ["cs.LG", "cs.AI", "math.ST"], "title": "Sample Paper One with ligature: file", "abstract": "This is a test abstract with multiple lines.", "submitted_at": "2023-01-01", "raw_file": "data/raw/records/2301.00001.json"}
```

### 4.3 Provenance Artifact (`data/raw/provenance.json`)
```json
{
  "source": "arxiv_oai",
  "metadata_url": "https://oaipmh.arxiv.org/oai",
  "fetched_at_utc": "2026-10-18T10:00:00.000000+00:00",
  "total_records": 200000
}
```

---

## 5. Idempotence & Restart Guarantees

The collector is safe to interrupt (Ctrl+C / `SIGINT` / `SIGKILL`) at any time:
1. **Manifest Resume**: On startup, existing entries in `data/raw/manifest.jsonl` are indexed into an in-memory set of canonical IDs.
2. **File Skip**: If `data/raw/records/<canonical_id>.json` already exists on disk, it is skipped without re-writing or re-indexing.
3. **Progress Bar Restoration**: `tqdm` initializes with `initial=collected_count, total=target_papers`.
4. **Target Cutoff**: If `collected_count >= target_papers`, the collector updates provenance and returns immediately without performing any network calls.

---

## 6. Preprocessing & Downstream Flow

Implementation: [`src/arxiv_mrl/data/preprocessing.py`](file:///Users/podgorskip/AGH/advanced-data-mining/hierarchy-aware-mrl/src/arxiv_mrl/data/preprocessing.py)

### 6.1 Two-Pass Deduplication
1. **Pass 1 (Canonical ID)**: Papers submitted under multiple versions (`v1`, `v2`, `v3`) are grouped by their canonical identifier. The version with the earliest `submitted_at` is preserved.
2. **Pass 2 (Text Hash)**: Compute normalized content signature:
   ```python
   text_hash = hashlib.sha256(f"{clean(title)} {clean(abstract)}".encode("utf-8")).hexdigest()
   ```
   If distinct canonical IDs share identical content, only the lowest ID with the earliest date is retained.

### 6.2 Per-Domain Chronological Splitting (80 / 10 / 10)
- Different arXiv domains exhibit vastly different publication volumes (e.g. `cs` generates 100k+ papers in 2 years, while `econ` requires 5+ years to reach thousands).
- A global chronological sort would place all early dates into `train` (absorbing high-volume domains) and later dates into `test` (over-representing low-volume domains).
- **Domain-Partitioned Chronological Split**:
  - Records are grouped by top-level domain (`cs`, `math`, `physics`, etc.).
  - Within each domain, records are sorted strictly chronologically by `submitted_at`.
  - An 80 / 10 / 10 split is applied per domain with **date-boundary tie preservation**: any papers sharing the identical submission date on a split cut are grouped together into the earlier partition to prevent future-data leakage.
  - A secondary stratified random split (`split_random`) is also computed and stored in `data/processed/splits.parquet` for temporal vs. random generalization comparisons.

### 6.3 Train-Only Vocabulary Fitting
- Vocabulary is constructed **strictly from the training split** to prevent data leakage.
- Words below `min_token_frequency` (default: 2) are mapped to `<unk>`.
- Persisted to `data/processed/vocabulary.txt` in the standard format:
  ```text
  <n_docs>
  <word_1>;<total_count>;<doc_count>
  <word_2>;<total_count>;<doc_count>
  ```

### 6.4 Multi-View Text Pipeline & Feature Normalization
The corpus is normalized into 5 distinct text views saved as Parquet tables in `data/processed/views/`:
1. `raw`: Original text cleaned of HTML/Unicode artifacts (used for pretrained transformers).
2. `neural`: Lowercased text retaining stopwords, punctuation, and syntax (used for BiGRU and Word2Vec).
3. `sparse`: Lowercased, punctuation removed, stopwords filtered, lemmatized with WordNet POS tags (used for TF-IDF and SVD).
4. `sparse_ngrams`: Sparse view extended with statistical bigram collocations discovered via Gensim Phrases.
5. `sparse_stem`: Sparse view using Snowball stemming instead of lemmatization (for morphological ablations).

### 6.5 Class Imbalance Weighting
To combat extreme arXiv category imbalance:
- Computes class weights at Group, Archive, and Category taxonomy tiers using the **Effective Number of Samples** formulation (Cui et al., 2019):
  $$E_n = \frac{1 - \beta}{1 - \beta^n}, \quad w_c = \frac{E_{n_c}}{\sum_j E_{n_j}}$$
- Saved to `data/processed/class_weights.json` for loss weighting during training.

### 6.6 Pandera Schema Validation Gates
Quality gates are enforced via Pandera schemas:
- `validate_raw`: Checks `RawManifestSchema` for field existence, ISO dates, and non-empty categories.
- `validate_processed`: Checks `ProcessedManifestSchema` for valid split assignments, token counts, and label taxonomy integrity.

### 6.7 Automated EDA & Corpus Diagnostics
- `arxiv-mrl eda` generates 9 publication-grade figures and an interactive Markdown diagnostic report at `outputs/reports/<fp>/eda/index.md`:
  - Cleaning funnel and filter drop counts
  - Domain vs. split quotas and year coverage
  - Heavy-tailed class frequency distributions
  - Token length distributions across text views
  - Zipf rank-frequency log-log regression and anomalous outlier detection
  - Category vocabulary similarity (Jaccard vs. DF-bonus)
  - Top TF-IDF distinctive terms per scientific domain
  - Truncated SVD / LSA reconstruction RMSE and explained variance vs. dimension $k$
  - Multi-label category co-occurrence matrix

### 6.8 On-Disk Pre-Tokenized Tensor Caching
- To maximize training throughput and eliminate redundant tokenization overhead across epochs:
  - Text is formatted via `compose_text(paper)` (`"<title>\n\n<abstract>"`).
  - Pre-tokenized sequences (`token_ids: [T]`, `attention_mask: [T]`), encoded multi-level target indices, and POS-tag distribution vectors (`pos_bow`) are saved directly to:
    `data/processed/tensors/<split>/<index>.pt`
  - In `PaperDataset.__getitem__`, workers load `.pt` files directly into memory with zero text processing.

---

## 7. Modular Execution, Airflow UI & Dynamic Paper Limits

### 7.1 Three Granular Ingestion Steps
The ingestion pipeline is partitioned into 3 isolated, observable steps:

```text
harvest (save XML pages) -> clean (NFKC normalize & save JSON records) -> manifest (index JSONL & provenance)
```

Each step can be executed individually or in full:
```bash
# Run step 1 only: harvest raw XML pages
make collect STEP=harvest TARGET_PAPERS=50

# Run step 2 only: parse, clean ligatures, collapse whitespace, and save records
make collect STEP=clean TARGET_PAPERS=50

# Run step 3 only: index cleaned records into manifest.jsonl and provenance.json
make collect STEP=manifest

# Run all 3 steps sequentially (default):
make collect TARGET_PAPERS=50
```

### 7.2 Dynamic Paper Limits for Testing
By default, `configs/data.yaml` sets `target_papers: 200000`. You can dynamically override this target for fast testing and verification without editing configuration files:

- **Via Make**:
  ```bash
  make collect TARGET_PAPERS=50
  make pipeline TARGET_PAPERS=50
  ```
- **Via CLI**:
  ```bash
  uv run arxiv-mrl collect --target-papers 50 --step all
  ```
- **Via Airflow**:
  Trigger the DAG with configuration in the Airflow Web UI (`http://localhost:8080`) or via:
  ```bash
  make airflow-trigger EXPERIMENT=baseline TARGET_PAPERS=50
  ```

### 7.3 Airflow UI TaskGroup & Visual Log Inspection
In `dags/arxiv_mrl_pipeline.py`, ingestion is structured into an expandable `TaskGroup("ingestion_and_cleaning")`:
- In the Airflow Graph and Grid views, `ingestion_and_cleaning` renders as a visual group containing `harvest_raw_pages >> clean_and_extract >> build_manifest`.
- In the task logs for `clean_and_extract` (accessible directly in the browser via Airflow's **Logs** tab or stderr), an inspection table renders sample text transformations:
  - arXiv ID and canonical ID
  - Before/after title and abstract
  - Ligature detection flags (identifying `\ufb00`–`\ufb06` conversions like `ﬁ` &rarr; `fi`)
  - Primary category assignments and submission dates

