# Embedding Extraction, `evaluate()` Orchestrator and MLflow Tracking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every model in the n x d x c grid (BoW+SVD, TF-IDF+SVD, Word2Vec, MiniLM, BiGRU MRL, Hierarchy-MRL) yields embeddings at widths {32, 64, 128, 256, 384, 512}, is scored by one pipeline into the same `metrics.json`, and is logged to MLflow.

**Architecture:** Two extraction paths (`extract_neural` from a Lightning checkpoint, `extract_text` from an `Embedder`) both return an `Extraction`. One `score_widths()` consumes it: trained heads where they exist, per-width linear probes (`LogisticRegression`) everywhere else, then `classification_metrics`, `hierarchical_consistency`, `retrieval_metrics`, clustering. `evaluate()` orchestrates, writes `outputs/results/<model>/metrics.json` (+ the per-run copy for neural models) and logs to MLflow.

**Tech Stack:** PyTorch, PyTorch Lightning (`load_from_checkpoint`), scikit-learn, gensim, sentence-transformers, MLflow, pytest, ruff, mypy (strict).

**Spec:** `docs/superpowers/specs/2026-10-26-embedding-extraction-evaluate-mlflow-design.md`

**Conventions (read first):**
- Run tests with `uv run --locked pytest <path> -v`. Final gate: `make check` (ruff lint + format check, mypy strict on `src/arxiv_mrl`, pytest).
- Line length 100; imports sorted (ruff `I`). Run `make format` before `make check`.
- `mypy --strict`: use `NDArray[np.float32]` (never bare `np.ndarray`); sklearn/gensim/sentence_transformers/mlflow are `ignore_missing_imports` (typed `Any`).
- Do **not** commit unless the user asks (repo rule). A single optional commit step is at the end.
- Deviations from the spec, decided while reading the code: Word2Vec is trained directly at 512-d (SVD cannot increase width); embeddings are written to `.npy` as artifacts but not read back as a cache; MLflow metrics are logged once (names carry the width, no `step`).

## File Structure

Create:
- `configs/evaluation.yaml` — evaluation widths, probe settings, output dirs.
- `src/arxiv_mrl/embeddings/__init__.py`, `base.py` (`Embedder`, `l2_normalize`), `sparse.py` (BoW/TF-IDF + SVD), `word2vec.py`, `huggingface.py`, `registry.py`.
- `src/arxiv_mrl/evaluation/corpus.py` — raw text per split + label tensors aligned to the tensor cache.
- `src/arxiv_mrl/evaluation/probe.py` — `fit_predict_probe`.
- `src/arxiv_mrl/evaluation/extraction.py` — `Extraction`, `extract_neural`, `extract_text`, `save_embeddings`.
- `src/arxiv_mrl/evaluation/scoring.py` — `ScoringContext`, `score_widths`.
- `src/arxiv_mrl/evaluation/tracking.py` — `flatten_metrics`, `log_to_mlflow`.
- Tests: `tests/test_evaluation_config.py`, `tests/test_embeddings.py`, `tests/test_probe.py`, `tests/test_scoring.py`, `tests/test_tracking.py`, `tests/test_evaluate_pipeline.py`.

Modify:
- `src/arxiv_mrl/utils/config.py` — `EvaluationConfig`.
- `src/arxiv_mrl/evaluation/evaluator.py` — rewritten orchestrator.
- `src/arxiv_mrl/cli.py`, `Makefile`, `docs/02-architecture-and-benchmark.md`.
- `tests/test_evaluation.py` — expectations for 384 / schema v2.

---

### Task 1: `EvaluationConfig` and `configs/evaluation.yaml`

**Files:**
- Create: `configs/evaluation.yaml`, `tests/test_evaluation_config.py`
- Modify: `src/arxiv_mrl/utils/config.py`

- [ ] **Step 1: Write the failing tests** — create `tests/test_evaluation_config.py`:

```python
"""Evaluation section of the project configuration."""

import shutil
from pathlib import Path

import pytest

from arxiv_mrl.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WIDTHS = (32, 64, 128, 256, 384, 512)


def _root(tmp_path: Path) -> Path:
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    return tmp_path


def test_evaluation_section_loads() -> None:
    cfg = load_config(REPO_ROOT, "mrl")
    assert cfg.evaluation.dimensions == DEFAULT_WIDTHS
    assert cfg.evaluation.results_dir == "outputs/results"
    assert cfg.evaluation.mlflow_experiment == "arxiv-mrl"


def test_evaluation_section_is_optional(tmp_path: Path) -> None:
    root = _root(tmp_path)
    (root / "configs" / "evaluation.yaml").unlink()
    assert load_config(root, "mrl").evaluation.dimensions == DEFAULT_WIDTHS


@pytest.mark.parametrize(
    "text",
    [
        "dimensions: [64, 32]\n",
        "dimensions: [32, 1024]\n",
        "dimensions: []\n",
        "probe_c: 0\n",
        "results_dir: ../escape\n",
        "bogus: 1\n",
    ],
)
def test_bad_evaluation_section_rejected(text: str, tmp_path: Path) -> None:
    root = _root(tmp_path)
    (root / "configs" / "evaluation.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(root, "mrl")
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run --locked pytest tests/test_evaluation_config.py -v`
Expected: FAIL (`AttributeError: 'ProjectConfig' object has no attribute 'evaluation'`, and the unlink test fails with `FileNotFoundError` because the yaml does not exist yet).

- [ ] **Step 3: Create `configs/evaluation.yaml`**

```yaml
dimensions: [32, 64, 128, 256, 384, 512]
probe_c: 1.0
probe_max_iter: 200
results_dir: outputs/results
embeddings_dir: outputs/embeddings
mlflow_experiment: arxiv-mrl
```

- [ ] **Step 4: Implement in `src/arxiv_mrl/utils/config.py`**

(a) Add after the `PretrainConfig` class (before `ExperimentConfig`):

```python
@dataclass(frozen=True)
class EvaluationConfig:
    """Evaluation widths, linear-probe settings and result locations; maps to evaluation.yaml."""

    dimensions: tuple[int, ...] = (32, 64, 128, 256, 384, 512)
    probe_c: float = 1.0
    probe_max_iter: int = 200
    results_dir: str = "outputs/results"
    embeddings_dir: str = "outputs/embeddings"
    mlflow_experiment: str = "arxiv-mrl"
```

(b) In `ProjectConfig`, after `pretrain: PretrainConfig = field(default_factory=PretrainConfig)` add:

```python
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
```

(c) Replace the `_section` signature header

```python
def _section[
    ConfigSection: (DataConfig, ModelConfig, TrainingConfig, ExperimentConfig, PretrainConfig)
](path: Path, cls: type[ConfigSection]) -> ConfigSection:
```

with

```python
def _section[
    ConfigSection: (
        DataConfig,
        ModelConfig,
        TrainingConfig,
        ExperimentConfig,
        PretrainConfig,
        EvaluationConfig,
    )
](path: Path, cls: type[ConfigSection]) -> ConfigSection:
```

(d) In `load_config`, replace

```python
    pretrain_path = folder / "pretrain.yaml"
```
with
```python
    pretrain_path = folder / "pretrain.yaml"
    evaluation_path = folder / "evaluation.yaml"
```
and replace
```python
        _section(pretrain_path, PretrainConfig) if pretrain_path.exists() else PretrainConfig(),
    )
```
with
```python
        _section(pretrain_path, PretrainConfig) if pretrain_path.exists() else PretrainConfig(),
        _section(evaluation_path, EvaluationConfig)
        if evaluation_path.exists()
        else EvaluationConfig(),
    )
```

(e) Add validation just before the `for path in (d.raw_dir, ...)` loop:

```python
    ev = config.evaluation
    _require(
        bool(ev.dimensions)
        and all(_integer(x) and x <= m.embedding_dim for x in ev.dimensions)
        and tuple(sorted(set(ev.dimensions))) == ev.dimensions,
        "evaluation dimensions must be unique, ascending and at most the embedding width",
    )
    _require(
        _number(ev.probe_c)
        and ev.probe_c > 0
        and _integer(ev.probe_max_iter)
        and bool(ev.mlflow_experiment),
        "Invalid probe settings or MLflow experiment name",
    )
```

and change the loop header

```python
    for path in (d.raw_dir, d.interim_dir, d.processed_dir, d.taxonomy_file, t.output_dir):
```
to
```python
    for path in (
        d.raw_dir,
        d.interim_dir,
        d.processed_dir,
        d.taxonomy_file,
        t.output_dir,
        ev.results_dir,
        ev.embeddings_dir,
    ):
```

- [ ] **Step 5: Run tests**

Run: `uv run --locked pytest tests/test_evaluation_config.py tests/test_config.py -v`
Expected: all PASS.

---

### Task 2: Embedder interface and the four baseline embedders

**Files:**
- Create: `src/arxiv_mrl/embeddings/__init__.py`, `base.py`, `sparse.py`, `word2vec.py`, `huggingface.py`, `registry.py`, `tests/test_embeddings.py`

- [ ] **Step 1: Write the failing tests** — create `tests/test_embeddings.py`:

```python
"""Baseline embedders: shapes, normalization, train-only fitting and the registry."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from arxiv_mrl.embeddings.base import l2_normalize
from arxiv_mrl.embeddings.huggingface import HuggingFaceEmbedder
from arxiv_mrl.embeddings.registry import EMBEDDERS, build_embedder
from arxiv_mrl.embeddings.sparse import bow_svd, tfidf_svd
from arxiv_mrl.embeddings.word2vec import Word2VecEmbedder
from arxiv_mrl.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
TEXTS = [f"alpha{i % 3} beta{i % 4} gamma{i % 5} shared token{i}" for i in range(30)]


def test_l2_normalize_rows_and_zero_rows() -> None:
    out = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    np.testing.assert_allclose(out[0], [0.6, 0.8], rtol=1e-6)
    assert not out[1].any()
    assert out.dtype == np.float32


@pytest.mark.parametrize("factory", [bow_svd, tfidf_svd])
def test_sparse_embedders_fit_on_train_only(factory: Any) -> None:
    emb = factory(0, min_df=1, max_df=1.0) if factory is tfidf_svd else factory(0, min_df=1)
    emb.fit(TEXTS[:20])
    assert 0 < emb.dim <= 19
    out = emb.encode(TEXTS[20:])
    assert out.shape == (10, emb.dim) and out.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)
    assert "token25" not in emb.vectorizer.vocabulary_  # held-out words never enter the vocabulary


def test_sparse_embedder_is_deterministic() -> None:
    a, b = tfidf_svd(3, min_df=1, max_df=1.0), tfidf_svd(3, min_df=1, max_df=1.0)
    a.fit(TEXTS)
    b.fit(TEXTS)
    np.testing.assert_allclose(a.encode(TEXTS), b.encode(TEXTS), atol=1e-6)


def test_sparse_embedder_rejects_tiny_corpus() -> None:
    with pytest.raises(ValueError, match="too small"):
        bow_svd(0, min_df=1).fit(["only one document"])


def test_word2vec_embedder_shapes_and_unknown_tokens() -> None:
    emb = Word2VecEmbedder(vector_size=16, epochs=2, min_count=1, seed=0)
    emb.fit(TEXTS)
    out = emb.encode(["alpha1 beta2", "completely unseen words"])
    assert out.shape == (2, 16) and emb.dim == 16 and out.dtype == np.float32
    assert np.linalg.norm(out[0]) == pytest.approx(1.0, abs=1e-5)
    assert not out[1].any()


class _StubModel:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return 6

    def encode(self, texts: list[str], **kwargs: Any) -> np.ndarray[Any, Any]:
        self.calls.append(kwargs)
        return np.tile(np.arange(1, 7, dtype=np.float64), (len(texts), 1))


def test_huggingface_embedder_uses_injected_loader() -> None:
    stub = _StubModel()
    emb = HuggingFaceEmbedder(loader=lambda name, device: stub)
    emb.fit([])
    assert emb.dim == 6 and emb.name == "minilm" and emb.family == "pretrained"
    out = emb.encode(["a", "b"])
    assert out.shape == (2, 6) and out.dtype == np.float32
    assert stub.calls[0]["normalize_embeddings"] is True


def test_registry_builds_every_embedder_without_loading_models() -> None:
    cfg = load_config(REPO_ROOT, "baseline")
    for name in EMBEDDERS:
        assert build_embedder(name, cfg).name == name
    with pytest.raises(ValueError, match="Unknown embedder"):
        build_embedder("nope", cfg)
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run --locked pytest tests/test_embeddings.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'arxiv_mrl.embeddings'`.

- [ ] **Step 3: Implement the package**

`src/arxiv_mrl/embeddings/__init__.py`:

```python
"""Baseline text embedders (BoW, TF-IDF, Word2Vec, pretrained HuggingFace) behind one interface."""
```

`src/arxiv_mrl/embeddings/base.py`:

```python
"""Common contract: fit on the train split only, then encode any texts to fixed-width vectors."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray


def l2_normalize(x: NDArray[np.floating[Any]]) -> NDArray[np.float32]:
    """Row-wise unit norm; all-zero rows stay zero."""
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norm, 1e-12)).astype(np.float32)


class Embedder(ABC):
    """``dim`` is the native width, known after ``fit``; evaluation skips wider prefixes."""

    name: str
    family: str  # "classical" | "pretrained"
    device: str = "cpu"
    dim: int = 0

    @abstractmethod
    def fit(self, texts: Sequence[str]) -> None:
        """Learn any state (vocabulary, IDF, SVD, word vectors) from train texts only."""

    @abstractmethod
    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """[N, dim] float32, L2-normalized rows."""
```

`src/arxiv_mrl/embeddings/sparse.py`:

```python
"""BoW and TF-IDF (LSA) embedders: sparse vectorizer followed by a truncated SVD."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from arxiv_mrl.embeddings.base import Embedder, l2_normalize


class SparseSvdEmbedder(Embedder):
    family = "classical"

    def __init__(
        self, name: str, vectorizer: Any, *, n_components: int = 512, seed: int = 0
    ) -> None:
        self.name = name
        self.vectorizer = vectorizer
        self.n_components = n_components
        self.seed = seed
        self.svd: Any = None

    def fit(self, texts: Sequence[str]) -> None:
        matrix = self.vectorizer.fit_transform(texts)
        components = min(self.n_components, matrix.shape[1] - 1, matrix.shape[0] - 1)
        if components < 1:
            raise ValueError(f"Corpus too small for {self.name}: need > 1 document and feature")
        self.svd = TruncatedSVD(n_components=components, random_state=self.seed).fit(matrix)
        self.dim = components

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        return l2_normalize(self.svd.transform(self.vectorizer.transform(texts)))


def bow_svd(seed: int, **vectorizer_kwargs: Any) -> SparseSvdEmbedder:
    """Binary bag-of-words -> TruncatedSVD(512)."""
    params: dict[str, Any] = {"binary": True, "ngram_range": (1, 1), "min_df": 2}
    return SparseSvdEmbedder(
        "bow_svd", CountVectorizer(**{**params, **vectorizer_kwargs}), seed=seed
    )


def tfidf_svd(seed: int, **vectorizer_kwargs: Any) -> SparseSvdEmbedder:
    """Sublinear TF-IDF over uni+bigrams -> TruncatedSVD(512) (LSA)."""
    params: dict[str, Any] = {
        "ngram_range": (1, 2),
        "min_df": 3,
        "max_df": 0.5,
        "sublinear_tf": True,
    }
    return SparseSvdEmbedder(
        "tfidf_svd", TfidfVectorizer(**{**params, **vectorizer_kwargs}), seed=seed
    )
```

`src/arxiv_mrl/embeddings/word2vec.py`:

```python
"""Word2Vec embedder: skip-gram vectors trained on the train split, mean-pooled per paper."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from arxiv_mrl.embeddings.base import Embedder, l2_normalize


class Word2VecEmbedder(Embedder):
    name = "w2v"
    family = "classical"

    def __init__(
        self,
        *,
        vector_size: int = 512,
        window: int = 5,
        epochs: int = 10,
        min_count: int = 2,
        sg: int = 1,
        seed: int = 0,
    ) -> None:
        self.vector_size = vector_size
        self.window = window
        self.epochs = epochs
        self.min_count = min_count
        self.sg = sg
        self.seed = seed
        self.model: Any = None

    def fit(self, texts: Sequence[str]) -> None:
        from gensim.models import Word2Vec

        self.model = Word2Vec(
            [t.lower().split() for t in texts],
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            sg=self.sg,
            epochs=self.epochs,
            seed=self.seed,
            workers=1,  # single worker + seed keeps training reproducible
        )
        self.dim = self.vector_size

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        vectors = self.model.wv
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            known = [vectors[w] for w in text.lower().split() if w in vectors]
            if known:
                out[i] = np.mean(known, axis=0)
        return l2_normalize(out)
```

`src/arxiv_mrl/embeddings/huggingface.py`:

```python
"""Pretrained sentence-transformers embedder (zero-shot, no fine-tuning)."""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from arxiv_mrl.embeddings.base import Embedder

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _default_loader(model_name: str, device: str) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device)


class HuggingFaceEmbedder(Embedder):
    """Nothing is learned; ``fit`` only loads the model and reads its native width."""

    name = "minilm"
    family = "pretrained"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        device: str = "cpu",
        batch_size: int = 64,
        loader: Callable[[str, str], Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._loader = loader
        self._model: Any = None

    def fit(self, texts: Sequence[str]) -> None:
        loader = self._loader or _default_loader  # looked up at call time (patchable in tests)
        self._model = loader(self.model_name, self.device)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)
```

`src/arxiv_mrl/embeddings/registry.py`:

```python
"""Name -> embedder factory for the benchmark's baseline models."""

from arxiv_mrl.embeddings.base import Embedder
from arxiv_mrl.embeddings.huggingface import HuggingFaceEmbedder
from arxiv_mrl.embeddings.sparse import bow_svd, tfidf_svd
from arxiv_mrl.embeddings.word2vec import Word2VecEmbedder
from arxiv_mrl.utils.config import ProjectConfig

EMBEDDERS = ("bow_svd", "tfidf_svd", "w2v", "minilm")


def build_embedder(name: str, config: ProjectConfig) -> Embedder:
    seed = config.training.seed
    if name == "bow_svd":
        return bow_svd(seed)
    if name == "tfidf_svd":
        return tfidf_svd(seed)
    if name == "w2v":
        return Word2VecEmbedder(vector_size=config.model.embedding_dim, seed=seed)
    if name == "minilm":
        return HuggingFaceEmbedder(device=config.training.device)
    raise ValueError(f"Unknown embedder {name!r}; choose from {EMBEDDERS}")
```

- [ ] **Step 4: Run tests**

Run: `uv run --locked pytest tests/test_embeddings.py -v`
Expected: all PASS. If `bow_svd(0, min_df=1)` on one document raises a vectorizer error instead of the `too small` message, set `min_df=1` is already passed; sklearn gives 1 sample so `matrix.shape[0] - 1 == 0` -> our ValueError. If the TF-IDF `max_df` pruning error appears, check the test passes `max_df=1.0`.

---

### Task 3: Raw text and aligned labels (`evaluation/corpus.py`)

**Files:**
- Create: `src/arxiv_mrl/evaluation/corpus.py`, `tests/test_evaluate_pipeline.py` (first tests; later tasks append)

- [ ] **Step 1: Write the failing tests** — create `tests/test_evaluate_pipeline.py`:

```python
"""Baseline-embedder evaluation end to end on a synthetic cache."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from test_training import PATHS, _write_cache

from arxiv_mrl.evaluation.corpus import collect_labels, load_split_texts
from arxiv_mrl.training.datamodule import CachedTensorDataset, resolve_dataset_paths
from arxiv_mrl.utils.config import load_config


def _write_manifest(root: Path) -> None:
    """Raw text per paper in cache order; paper i has category i % 5, as in `_write_cache`."""
    rows = []
    for split, size in (("train", 40), ("val", 10), ("test", 10)):
        for i in range(size):
            c = i % 5
            noise = " ".join(f"noise{(i * 7 + j) % 23}" for j in range(8))
            rows.append(
                {
                    "split": split,
                    "title": f"Paper on topic{c}",
                    "abstract": f"category{c} category{c} category{c} {noise}",
                }
            )
    pd.DataFrame(rows).to_pickle(root / "data" / "processed" / "manifest.pkl")


def test_load_split_texts_aligns_with_cache(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    _write_manifest(tmp_path)
    paths = resolve_dataset_paths(load_config(tmp_path, "baseline"), tmp_path)
    texts = load_split_texts(paths, "test", expected=10)
    assert len(texts) == 10
    assert texts[3].startswith("Paper on topic3\n\ncategory3")
    with pytest.raises(ValueError, match="out of sync"):
        load_split_texts(paths, "test", expected=9)


def test_load_split_texts_requires_manifest(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    paths = resolve_dataset_paths(load_config(tmp_path, "baseline"), tmp_path)
    with pytest.raises(FileNotFoundError, match="manifest.pkl"):
        load_split_texts(paths, "train", expected=40)


def test_collect_labels_reads_targets_and_masks(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    labels = collect_labels(CachedTensorDataset(tmp_path / "data/processed/tensors/test"))
    assert labels.targets["category"].tolist() == [i % 5 for i in range(10)]
    assert labels.masks["archive"].tolist() == [PATHS[i % 5][2] for i in range(10)]
    assert labels.masks["category"].dtype.is_floating_point is False
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run --locked pytest tests/test_evaluate_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'arxiv_mrl.evaluation.corpus'`.

- [ ] **Step 3: Implement** — create `src/arxiv_mrl/evaluation/corpus.py`:

```python
"""Raw text per split (for text embedders) and labels aligned with the tensor cache."""

from dataclasses import dataclass
from datetime import date

import pandas as pd
import torch
from torch import Tensor

from arxiv_mrl.data.dataset import PaperRecord, compose_text
from arxiv_mrl.training.datamodule import CachedTensorDataset, DatasetPaths

LEVELS = ("group", "archive", "category")


@dataclass(frozen=True)
class SplitLabels:
    """Per-level targets [N] and validity masks [N] (False = level absent for that paper)."""

    targets: dict[str, Tensor]
    masks: dict[str, Tensor]


def _compose(title: str, abstract: str) -> str:
    record = PaperRecord("", title, abstract, date.min, "", ())
    return compose_text(record)


def load_split_texts(paths: DatasetPaths, split: str, *, expected: int) -> list[str]:
    """Title + abstract per paper, in the row order `build_tensor_cache` wrote the tensors."""
    manifest = paths.processed / "manifest.pkl"
    if not manifest.exists():
        raise FileNotFoundError(f"Processed manifest missing: {manifest}; run `make preprocess`")
    frame = pd.read_pickle(manifest)
    rows = frame[frame["split"] == split].reset_index(drop=True)
    if len(rows) != expected:
        raise ValueError(
            f"manifest.pkl has {len(rows)} {split!r} papers but the tensor cache has {expected}; "
            "out of sync, re-run preprocessing"
        )
    return [_compose(str(r.title), str(r.abstract)) for r in rows.itertuples()]


def collect_labels(dataset: CachedTensorDataset) -> SplitLabels:
    """Stack every cached example's targets and masks, in index order."""
    targets: dict[str, list[Tensor]] = {level: [] for level in LEVELS}
    masks: dict[str, list[Tensor]] = {level: [] for level in LEVELS}
    for i in range(len(dataset)):
        example = dataset[i]
        for level in LEVELS:
            targets[level].append(example["targets"][level])
            masks[level].append(example["target_mask"][level])
    return SplitLabels(
        {level: torch.stack(v) for level, v in targets.items()},
        {level: torch.stack(v).bool() for level, v in masks.items()},
    )
```

- [ ] **Step 4: Run tests**

Run: `uv run --locked pytest tests/test_evaluate_pipeline.py -v`
Expected: 3 PASS.

---

### Task 4: Linear probe (`evaluation/probe.py`)

**Files:**
- Create: `src/arxiv_mrl/evaluation/probe.py`, `tests/test_probe.py`

- [ ] **Step 1: Write the failing tests** — create `tests/test_probe.py`:

```python
"""Linear probe: prediction, top-k ids, masking and degenerate labels."""

import pytest
import torch

from arxiv_mrl.evaluation.probe import fit_predict_probe


def _blobs() -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    centers = torch.tensor([[5.0, 0.0], [0.0, 5.0], [-5.0, -5.0]])
    y = torch.arange(3).repeat(20)
    return centers[y] + 0.1 * torch.randn(60, 2, generator=gen), y


def _probe(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor):  # noqa: ANN202
    return fit_predict_probe(x, y, mask, x, top_k=3, c=1.0, max_iter=200, seed=0)


def test_probe_separates_blobs_and_returns_top_k() -> None:
    x, y = _blobs()
    pred, top = _probe(x, y, torch.ones(60, dtype=torch.bool))
    assert (pred == y).all()
    assert top.shape == (60, 3) and (top[:, 0] == pred).all()
    assert set(top[0].tolist()) == {0, 1, 2}


def test_probe_ignores_masked_training_rows() -> None:
    x, y = _blobs()
    pred, _ = _probe(x, y, y != 2)
    assert 2 not in pred.tolist()


def test_probe_single_class_predicts_constant() -> None:
    x, y = _blobs()
    pred, top = _probe(x, y, y == 1)
    assert pred.unique().tolist() == [1] and top.shape == (60, 1)


def test_probe_requires_labeled_rows() -> None:
    x, y = _blobs()
    with pytest.raises(ValueError, match="labeled"):
        _probe(x, y, torch.zeros(60, dtype=torch.bool))
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run --locked pytest tests/test_probe.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'arxiv_mrl.evaluation.probe'`.

- [ ] **Step 3: Implement** — create `src/arxiv_mrl/evaluation/probe.py`:

```python
"""Linear probes: the classifier ``c`` for embeddings without trained heads."""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from torch import Tensor


def fit_predict_probe(
    train_x: Tensor,
    train_y: Tensor,
    train_mask: Tensor,
    test_x: Tensor,
    *,
    top_k: int,
    c: float,
    max_iter: int,
    seed: int,
) -> tuple[Tensor, Tensor]:
    """Softmax regression on L2-normalized vectors -> (prediction [N], top-k class ids [N, k]).

    Fitted on the labeled (``train_mask``) training rows only. With a single labeled class the
    probe predicts that class; ``k`` is then 1 and the top-k width shrinks accordingly.
    """
    if not bool(train_mask.any()):
        raise ValueError("Probe needs at least one labeled training example")
    x = F.normalize(train_x[train_mask].float(), dim=-1).numpy()
    y = train_y[train_mask].numpy()
    x_test = F.normalize(test_x.float(), dim=-1).numpy()

    classes = np.unique(y)
    if classes.size == 1:
        ids = np.repeat(classes[None, :], x_test.shape[0], axis=0)
    else:
        probe = LogisticRegression(C=c, max_iter=max_iter, random_state=seed).fit(x, y)
        order = np.argsort(-probe.predict_proba(x_test), axis=1, kind="stable")[:, :top_k]
        ids = probe.classes_[order]
    top = torch.from_numpy(ids).long()
    return top[:, 0].clone(), top
```

- [ ] **Step 4: Run tests**

Run: `uv run --locked pytest tests/test_probe.py -v`
Expected: 4 PASS (a `ConvergenceWarning` is acceptable).

---

### Task 5: Extraction and per-width scoring

**Files:**
- Create: `src/arxiv_mrl/evaluation/extraction.py`, `src/arxiv_mrl/evaluation/scoring.py`, `tests/test_scoring.py`

- [ ] **Step 1: Write the failing tests** — create `tests/test_scoring.py`:

```python
"""Embedding extraction containers and per-width scoring (head vs probe)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from test_training import LABEL_MAPS, NODES, PATHS

from arxiv_mrl.data.taxonomy import Taxonomy
from arxiv_mrl.embeddings.base import Embedder
from arxiv_mrl.evaluation.corpus import LEVELS, SplitLabels
from arxiv_mrl.evaluation.extraction import Extraction, extract_text, save_embeddings
from arxiv_mrl.evaluation.scoring import ScoringContext, score_widths

EMBED_DIM = 16


def _labels(categories: list[int]) -> SplitLabels:
    cat = torch.tensor(categories)
    return SplitLabels(
        targets={
            "group": torch.tensor([PATHS[c][0] for c in categories]),
            "archive": torch.tensor([PATHS[c][1] for c in categories]),
            "category": cat,
        },
        masks={
            "group": torch.ones(len(categories), dtype=torch.bool),
            "archive": torch.tensor([PATHS[c][2] for c in categories]),
            "category": torch.ones(len(categories), dtype=torch.bool),
        },
    )


def _embeddings(categories: list[int], seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    x = 0.01 * torch.randn(len(categories), EMBED_DIM, generator=gen)
    x[torch.arange(len(categories)), 2 * torch.tensor(categories)] += 5.0
    return x


def _extraction(train: list[int], test: list[int]) -> Extraction:
    test_labels = _labels(test)
    cat = test_labels.targets["category"]
    head = {10: {level: test_labels.targets[level] for level in LEVELS}}  # perfect trained heads
    topk = {10: torch.stack([cat, (cat + 1) % 5, (cat + 2) % 5], dim=1)}
    return Extraction(_embeddings(train, 1), _embeddings(test, 2), head, topk, 1.5, "cpu")


def _context(dimensions: tuple[int, ...]) -> ScoringContext:
    return ScoringContext(
        levels=LEVELS,
        dimensions=dimensions,
        id_to_label={lvl: {i: n for n, i in m.items()} for lvl, m in LABEL_MAPS.items()},
        taxonomy=Taxonomy(NODES),
        num_categories=5,
        retrieval_k=(1, 5),
        seed=0,
        probe_c=1.0,
        probe_max_iter=200,
    )


def test_score_widths_uses_heads_where_trained_and_probes_elsewhere() -> None:
    train, test = [i % 5 for i in range(40)], [i % 5 for i in range(10)]
    widths = score_widths(
        _extraction(train, test), _labels(train), _labels(test), _context((10, 16, 32))
    )
    assert set(widths) == {"10", "16"}  # 32 exceeds the 16-d embedding and is skipped
    assert widths["10"]["classifier"] == "head" and widths["16"]["classifier"] == "probe"
    for dim, entry in widths.items():
        assert entry["accuracy"] == pytest.approx(1.0)
        assert entry["macro_f1"] == pytest.approx(1.0)
        assert entry["micro_f1"] == pytest.approx(1.0)
        assert entry["top3_accuracy"] == pytest.approx(1.0)
        assert entry["group_accuracy"] == pytest.approx(1.0)
        assert entry["hierarchical_consistency"] == pytest.approx(1.0)
        assert entry["embedding_bytes_per_paper"] == int(dim) * 4
        assert {"precision@1", "recall@5", "mrr@5"} <= set(entry["retrieval"])
        assert {"group", "category"} <= set(entry["clustering"])
        assert "archive" not in entry["clustering"]  # one valid archive class in the test split


def test_score_widths_without_hierarchy_levels_omits_consistency() -> None:
    train, test = [i % 5 for i in range(40)], [i % 5 for i in range(10)]
    ctx = _context((16,))
    flat = ScoringContext(**{**ctx.__dict__, "levels": ("category",)})
    entry = score_widths(_extraction(train, test), _labels(train), _labels(test), flat)["16"]
    assert "hierarchical_consistency" not in entry and "group_accuracy" not in entry
    assert entry["accuracy"] == pytest.approx(1.0)


class _FakeEmbedder(Embedder):
    name = "fake"
    family = "classical"

    def __init__(self) -> None:
        self.fitted_on: list[str] = []

    def fit(self, texts: list[str]) -> None:  # type: ignore[override]
        self.fitted_on = list(texts)
        self.dim = 4

    def encode(self, texts: list[str]) -> NDArray[np.float32]:  # type: ignore[override]
        return np.ones((len(texts), 4), dtype=np.float32)


def test_extract_text_fits_on_train_only() -> None:
    embedder = _FakeEmbedder()
    ex = extract_text(embedder, ["a", "b", "c"], ["d", "e"])
    assert embedder.fitted_on == ["a", "b", "c"]
    assert ex.train.shape == (3, 4) and ex.test.shape == (2, 4) and ex.dim == 4
    assert ex.head_preds == {} and ex.head_topk == {}
    assert ex.latency_us_per_paper >= 0.0 and ex.device == "cpu"


def test_save_embeddings_roundtrip(tmp_path: Path) -> None:
    ex = Extraction(torch.ones(3, 4), torch.zeros(2, 4), {}, {}, 0.0, "cpu")
    save_embeddings(ex, tmp_path / "out")
    assert np.load(tmp_path / "out" / "train.npy").shape == (3, 4)
    assert np.load(tmp_path / "out" / "test.npy").shape == (2, 4)
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run --locked pytest tests/test_scoring.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'arxiv_mrl.evaluation.extraction'`.

- [ ] **Step 3: Implement `src/arxiv_mrl/evaluation/extraction.py`**

```python
"""Embedding extraction: full-width vectors (plus trained-head outputs) for train and test."""

import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from arxiv_mrl.data.dataset import PaperBatch
from arxiv_mrl.embeddings.base import Embedder
from arxiv_mrl.models.mrl import PaperClassifier

TOP_K_CATEGORY = 3


@dataclass(frozen=True)
class Extraction:
    """Everything scoring needs from one model, independent of how it was produced.

    ``train``/``test`` are full-width [N, D] embeddings (a width ``d`` is the prefix ``[:, :d]``).
    ``head_preds`` / ``head_topk`` hold the *test* outputs of trained heads per width (neural
    models only): level -> predicted ids, and category top-k ids [N, k].
    """

    train: Tensor
    test: Tensor
    head_preds: dict[int, dict[str, Tensor]]
    head_topk: dict[int, Tensor]
    latency_us_per_paper: float
    device: str

    @property
    def dim(self) -> int:
        return int(self.test.size(1))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def _infer(
    model: PaperClassifier, loader: DataLoader[PaperBatch], device: torch.device
) -> tuple[Tensor, dict[int, dict[str, Tensor]], dict[int, Tensor], float]:
    """One pass: full embeddings, per-width head predictions, category top-k and timing."""
    embeddings: list[Tensor] = []
    preds: dict[int, dict[str, list[Tensor]]] = {d: defaultdict(list) for d in model.dimensions}
    top_k: dict[int, list[Tensor]] = {d: [] for d in model.dimensions}
    elapsed, papers = 0.0, 0
    for i, batch in enumerate(loader):
        tokens = batch["token_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        if i == 0:  # warm-up, excluded from timing
            model(tokens, mask)
        _sync(device)
        t0 = time.perf_counter()
        embedding = model.embed(tokens, mask)
        logits = model.heads(model.prefixes(embedding))
        _sync(device)
        elapsed += time.perf_counter() - t0
        papers += tokens.size(0)

        embeddings.append(embedding.cpu())
        for dim, per_level in logits.items():
            for level, level_logits in per_level.items():
                preds[dim][level].append(level_logits.argmax(dim=-1).cpu())
            if "category" in per_level:
                k = min(TOP_K_CATEGORY, per_level["category"].size(1))
                top_k[dim].append(per_level["category"].topk(k, dim=-1).indices.cpu())
    return (
        torch.cat(embeddings),
        {d: {k: torch.cat(v) for k, v in p.items()} for d, p in preds.items()},
        {d: torch.cat(v) for d, v in top_k.items()},
        elapsed / papers * 1e6,
    )


def extract_neural(
    model: PaperClassifier,
    test_loader: DataLoader[PaperBatch],
    train_loader: DataLoader[PaperBatch],
    device: torch.device,
) -> Extraction:
    test, preds, top_k, latency = _infer(model, test_loader, device)
    train, *_ = _infer(model, train_loader, device)
    return Extraction(train, test, preds, top_k, latency, device.type)


def extract_text(
    embedder: Embedder, train_texts: Sequence[str], test_texts: Sequence[str]
) -> Extraction:
    """Fit on the train texts only. Latency covers the full text -> vector path for the test set."""
    embedder.fit(train_texts)
    train = torch.from_numpy(embedder.encode(train_texts))
    start = time.perf_counter()
    test = torch.from_numpy(embedder.encode(test_texts))
    latency = (time.perf_counter() - start) / max(len(test_texts), 1) * 1e6
    return Extraction(train, test, {}, {}, latency, embedder.device)


def save_embeddings(extraction: Extraction, directory: Path) -> None:
    """Write full-width embeddings as .npy artifacts for downstream analysis."""
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "train.npy", extraction.train.numpy())
    np.save(directory / "test.npy", extraction.test.numpy())
```

- [ ] **Step 4: Implement `src/arxiv_mrl/evaluation/scoring.py`**

```python
"""Per-width scoring shared by every model: trained heads where they exist, probes elsewhere."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from torch import Tensor

from arxiv_mrl.data.taxonomy import Taxonomy
from arxiv_mrl.evaluation.clustering import clustering_metrics
from arxiv_mrl.evaluation.corpus import SplitLabels
from arxiv_mrl.evaluation.extraction import TOP_K_CATEGORY, Extraction
from arxiv_mrl.evaluation.metrics import (
    classification_metrics,
    hierarchical_consistency,
    predicted_paths,
)
from arxiv_mrl.evaluation.probe import fit_predict_probe
from arxiv_mrl.evaluation.retrieval import retrieval_metrics

CLUSTER_LEVELS = ("group", "archive", "category")


@dataclass(frozen=True)
class ScoringContext:
    levels: tuple[str, ...]  # levels classified at probed widths; must include "category"
    dimensions: tuple[int, ...]  # widths to score; those above the embedding width are skipped
    id_to_label: Mapping[str, Mapping[int, str]]
    taxonomy: Taxonomy
    num_categories: int
    retrieval_k: tuple[int, ...]
    seed: int
    probe_c: float
    probe_max_iter: int


def _predictions(
    extraction: Extraction, train: SplitLabels, ctx: ScoringContext, dim: int
) -> tuple[dict[str, Tensor], Tensor, str]:
    """(per-level test predictions, category top-k ids, "head" | "probe") at one width."""
    if dim in extraction.head_preds:
        return extraction.head_preds[dim], extraction.head_topk[dim], "head"
    pred: dict[str, Tensor] = {}
    top: Tensor | None = None
    for level in ctx.levels:
        level_pred, level_top = fit_predict_probe(
            extraction.train[:, :dim],
            train.targets[level],
            train.masks[level],
            extraction.test[:, :dim],
            top_k=TOP_K_CATEGORY,
            c=ctx.probe_c,
            max_iter=ctx.probe_max_iter,
            seed=ctx.seed,
        )
        pred[level] = level_pred
        if level == "category":
            top = level_top
    assert top is not None
    return pred, top, "probe"


def score_widths(
    extraction: Extraction, train: SplitLabels, test: SplitLabels, ctx: ScoringContext
) -> dict[str, dict[str, Any]]:
    """Classification, hierarchy, retrieval and clustering metrics at every available width."""
    valid = test.masks["category"]
    corpus_valid = train.masks["category"]
    widths: dict[str, dict[str, Any]] = {}
    for dim in ctx.dimensions:
        if dim > extraction.dim:
            continue
        pred, top, source = _predictions(extraction, train, ctx, dim)
        entry: dict[str, Any] = classification_metrics(
            pred["category"][valid], test.targets["category"][valid], num_classes=ctx.num_categories
        )
        hits = (top == test.targets["category"].unsqueeze(1)).any(dim=1)
        entry["top3_accuracy"] = float(hits[valid].float().mean())
        if "group" in pred:
            group_valid = test.masks["group"]
            if bool(group_valid.any()):
                group_hits = pred["group"] == test.targets["group"]
                entry["group_accuracy"] = float(group_hits[group_valid].float().mean())
        if all(level in pred for level in CLUSTER_LEVELS):
            paths = predicted_paths(
                pred["group"].tolist(),
                pred["archive"].tolist(),
                pred["category"].tolist(),
                ctx.id_to_label,
                ctx.taxonomy,
            )
            entry["hierarchical_consistency"] = hierarchical_consistency(paths, ctx.taxonomy)
        entry["retrieval"] = retrieval_metrics(
            extraction.test[valid][:, :dim],
            extraction.train[corpus_valid][:, :dim],
            test.targets["category"][valid],
            train.targets["category"][corpus_valid],
            ks=ctx.retrieval_k,
        )
        entry["clustering"] = {}
        for level in CLUSTER_LEVELS:
            level_valid = test.masks[level]
            labels = test.targets[level][level_valid]
            if labels.unique().numel() < 2:
                continue  # nothing to cluster against at this level
            entry["clustering"][level] = clustering_metrics(
                extraction.test[level_valid][:, :dim], labels, seed=ctx.seed
            )
        entry["classifier"] = source
        entry["embedding_bytes_per_paper"] = dim * 4  # float32
        widths[str(dim)] = entry
    return widths
```

- [ ] **Step 5: Run tests**

Run: `uv run --locked pytest tests/test_scoring.py -v`
Expected: 4 PASS. If `predicted_paths` complains about the `id_to_label` type under mypy later, widen its annotation rather than copying the mapping.

---

### Task 6: MLflow tracking (`evaluation/tracking.py`)

**Files:**
- Create: `src/arxiv_mrl/evaluation/tracking.py`, `tests/test_tracking.py`

- [ ] **Step 1: Write the failing tests** — create `tests/test_tracking.py`:

```python
"""Flattening metrics for MLflow and logging an evaluation run."""

from pathlib import Path

import pytest

from arxiv_mrl.evaluation.tracking import flatten_metrics, log_to_mlflow
from arxiv_mrl.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = {
    "model": "tfidf_svd",
    "model_family": "classical",
    "latency_us_per_paper": 12.5,
    "widths": {"64": {"accuracy": 0.5}},
}


def test_flatten_metrics_nested_sanitized_numeric_only() -> None:
    widths = {
        "64": {
            "accuracy": 0.5,
            "classifier": "head",
            "flag": True,
            "retrieval": {"precision@1": 0.25},
            "clustering": {"group": {"nmi": 0.1}},
        }
    }
    assert flatten_metrics(widths) == {
        "test/d64/accuracy": 0.5,
        "test/d64/retrieval/precision_at_1": 0.25,
        "test/d64/clustering/group/nmi": 0.1,
    }


def test_log_to_mlflow_records_metrics_tags_and_artifact(tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    cfg = load_config(REPO_ROOT, "baseline")
    artifact = tmp_path / "metrics.json"
    artifact.write_text("{}", encoding="utf-8")
    previous = mlflow.get_tracking_uri()

    assert log_to_mlflow(RESULTS, artifact, tmp_path, cfg) is True
    assert mlflow.get_tracking_uri() == previous  # global tracking URI restored

    client = mlflow.MlflowClient(tracking_uri=(tmp_path / "outputs" / "mlruns").resolve().as_uri())
    experiment = client.get_experiment_by_name("arxiv-mrl")
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].data.metrics["test/d64/accuracy"] == 0.5
    assert runs[0].data.metrics["test/latency_us_per_paper"] == 12.5
    assert runs[0].data.tags["model"] == "tfidf_svd"
    assert [a.path for a in client.list_artifacts(runs[0].info.run_id)] == ["metrics.json"]


def test_log_to_mlflow_skips_when_not_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("arxiv_mrl.evaluation.tracking.importlib.util.find_spec", lambda name: None)
    cfg = load_config(REPO_ROOT, "baseline")
    assert log_to_mlflow(RESULTS, tmp_path / "metrics.json", tmp_path, cfg) is False
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run --locked pytest tests/test_tracking.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'arxiv_mrl.evaluation.tracking'`.

- [ ] **Step 3: Implement** — create `src/arxiv_mrl/evaluation/tracking.py`:

```python
"""MLflow logging of evaluation results; optional, like the trainer's logger."""

import importlib.util
import logging
import math
from pathlib import Path
from typing import Any

from arxiv_mrl.utils.config import ProjectConfig

logger = logging.getLogger(__name__)


def flatten_metrics(widths: dict[str, Any]) -> dict[str, float]:
    """``{"64": {"retrieval": {"precision@1": x}}}`` -> ``{"test/d64/retrieval/precision_at_1": x}``.

    Non-numeric values (e.g. the classifier source) are dropped; "@" is not a legal MLflow key
    character.
    """
    flat: dict[str, float] = {}

    def walk(prefix: str, node: dict[str, Any]) -> None:
        for key, value in node.items():
            name = f"{prefix}/{str(key).replace('@', '_at_')}"
            if isinstance(value, dict):
                walk(name, value)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                if math.isfinite(value):
                    flat[name] = float(value)

    for dim, entry in widths.items():
        walk(f"test/d{dim}", entry)
    return flat


def log_to_mlflow(
    results: dict[str, Any], artifact: Path, root: Path, config: ProjectConfig
) -> bool:
    """Log test metrics (one ``mlflow.log_metrics`` call) and the metrics.json artifact."""
    if importlib.util.find_spec("mlflow") is None:
        logger.info("MLflow not installed; skipping tracking (`uv sync --group tracking`)")
        return False
    import mlflow

    tracking_uri = (root / config.training.output_dir / "mlruns").resolve().as_uri()
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    try:
        mlflow.set_experiment(config.evaluation.mlflow_experiment)
        with mlflow.start_run(run_name=f"eval-{results['model']}"):
            mlflow.set_tags(
                {
                    "stage": "evaluate",
                    "model": results["model"],
                    "model_family": results["model_family"],
                }
            )
            metrics = flatten_metrics(results["widths"])
            metrics["test/latency_us_per_paper"] = float(results["latency_us_per_paper"])
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(artifact))
    finally:
        mlflow.set_tracking_uri(previous)
    return True
```

- [ ] **Step 4: Run tests**

Run: `uv run --locked pytest tests/test_tracking.py -v`
Expected: 3 PASS. If MLflow rejects a metric name, print `flatten_metrics` output and extend the sanitizer (allowed: alphanumerics, `_ - . space /`).

---

### Task 7: Rewrite `evaluate()` (Lightning checkpoint loading, embedders, outputs, tracking)

**Files:**
- Modify: `src/arxiv_mrl/evaluation/evaluator.py` (full rewrite below)
- Modify: `tests/test_evaluation.py`, `tests/test_evaluate_pipeline.py`

- [ ] **Step 1: Update `tests/test_evaluation.py` for the new contract (these should fail first)**

In `test_evaluate_writes_metrics_for_every_width`:
- replace `assert set(metrics["widths"]) == {"32", "64", "128", "256", "512"}` with
  ```python
      assert set(metrics["widths"]) == {"32", "64", "128", "256", "384", "512"}
      assert metrics["schema_version"] == 2 and metrics["model"] == "hierarchy_mrl"
      assert metrics["model_family"] == "neural"
      standard = tmp_path / "outputs" / "results" / "hierarchy_mrl" / "metrics.json"
      assert json.loads(standard.read_text(encoding="utf-8")) == metrics
  ```
- after `assert entry["embedding_bytes_per_paper"] == int(dim) * 4` add
  ```python
          assert entry["classifier"] == ("probe" if dim == "384" else "head")
  ```

In `test_evaluate_flat_experiment_and_explicit_checkpoint`, after the `widths == {"512"}` assertion add
```python
    assert metrics["widths"]["512"]["classifier"] == "head"
```

- [ ] **Step 2: Append embedder-path tests to `tests/test_evaluate_pipeline.py`**

Add these imports at the top (merge with the existing import block, keep sorted): `import dataclasses`, `import json`, `from typing import Any`, `import numpy as np`, `from arxiv_mrl.evaluation.evaluator import evaluate`. Then append:

```python
class _StubMiniLM:
    """Stands in for sentence-transformers: 8-d deterministic vectors, no download."""

    def get_sentence_embedding_dimension(self) -> int:
        return 8

    def encode(self, texts: list[str], **kwargs: Any) -> np.ndarray[Any, Any]:
        rng = np.random.default_rng(0)
        return rng.normal(size=(len(texts), 8))


def _small_config(root: Path):  # noqa: ANN202
    cfg = load_config(root, "baseline")
    return dataclasses.replace(
        cfg,
        model=dataclasses.replace(cfg.model, token_embedding_dim=16),
        training=dataclasses.replace(cfg.training, batch_size=8, num_workers=0, device="cpu"),
        evaluation=dataclasses.replace(cfg.evaluation, dimensions=(4, 8, 16)),
    )


@pytest.mark.parametrize(
    ("name", "family", "widths"),
    [
        ("bow_svd", "classical", {"4", "8", "16"}),
        ("tfidf_svd", "classical", {"4", "8", "16"}),
        ("w2v", "classical", {"4", "8", "16"}),
        ("minilm", "pretrained", {"4", "8"}),  # 8-d stub: wider prefixes are skipped
    ],
)
def test_evaluate_baseline_embedders(
    name: str, family: str, widths: set[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cache(tmp_path)
    _write_manifest(tmp_path)
    monkeypatch.setattr(
        "arxiv_mrl.embeddings.huggingface._default_loader", lambda model_name, device: _StubMiniLM()
    )
    out = evaluate(_small_config(tmp_path), tmp_path, embedder=name)

    assert out == tmp_path / "outputs" / "results" / name / "metrics.json"
    metrics = json.loads(out.read_text(encoding="utf-8"))
    assert metrics["schema_version"] == 2 and metrics["model"] == name
    assert metrics["model_family"] == family and "experiment" not in metrics
    assert metrics["num_test_papers"] == 10 and metrics["latency_us_per_paper"] > 0
    assert set(metrics["widths"]) == widths
    for entry in metrics["widths"].values():
        assert entry["classifier"] == "probe"
        for key in ("accuracy", "macro_f1", "micro_f1", "top3_accuracy", "group_accuracy"):
            assert 0.0 <= entry[key] <= 1.0
        assert 0.0 <= entry["hierarchical_consistency"] <= 1.0
        assert entry["top3_accuracy"] >= entry["accuracy"]
        assert {"precision@1", "recall@10", "mrr@10"} <= set(entry["retrieval"])
    assert (tmp_path / "outputs" / "embeddings" / name / "train.npy").exists()
    assert (tmp_path / "outputs" / "embeddings" / name / "test.npy").exists()
    assert (tmp_path / "outputs" / "mlruns").exists()  # MLflow run was logged


def test_evaluate_rejects_checkpoint_and_embedder_together(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    cfg = _small_config(tmp_path)
    with pytest.raises(ValueError, match="either"):
        evaluate(cfg, tmp_path, tmp_path / "x.ckpt", embedder="w2v")


def test_evaluate_unknown_embedder(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    with pytest.raises(ValueError, match="Unknown embedder"):
        evaluate(_small_config(tmp_path), tmp_path, embedder="nope")


def test_evaluate_embedder_needs_manifest(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    with pytest.raises(FileNotFoundError, match="manifest.pkl"):
        evaluate(_small_config(tmp_path), tmp_path, embedder="bow_svd")
```

- [ ] **Step 3: Run to verify failures**

Run: `uv run --locked pytest tests/test_evaluation.py tests/test_evaluate_pipeline.py -v`
Expected: FAIL (the old evaluator has no `embedder` argument, no 384 width, no `classifier`/`model` keys).

- [ ] **Step 4: Rewrite `src/arxiv_mrl/evaluation/evaluator.py`** (replace the whole file):

```python
"""Checkpoint and baseline-embedder evaluation producing common, comparable result artifacts."""

import json
import logging
from pathlib import Path
from typing import Any

import torch

from arxiv_mrl.embeddings.registry import build_embedder
from arxiv_mrl.evaluation.corpus import LEVELS, collect_labels, load_split_texts
from arxiv_mrl.evaluation.extraction import (
    Extraction,
    extract_neural,
    extract_text,
    save_embeddings,
)
from arxiv_mrl.evaluation.scoring import ScoringContext, score_widths
from arxiv_mrl.evaluation.tracking import log_to_mlflow
from arxiv_mrl.models.mrl import PaperClassifier
from arxiv_mrl.training.datamodule import ArxivDataModule
from arxiv_mrl.training.module import CHECKPOINT_KEY, PaperLightningModule
from arxiv_mrl.utils.config import ProjectConfig

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 2
_DEVICES = {"cpu": "cpu", "cuda": "cuda", "mps": "mps"}


def find_latest_checkpoint(root: Path, config: ProjectConfig) -> Path:
    """Best checkpoint of the newest run of this experiment, per its fit_summary.json."""
    runs = root / config.training.output_dir / config.experiment.name
    summaries = sorted(runs.glob("*/results/fit_summary.json")) if runs.exists() else []
    if not summaries:
        raise FileNotFoundError(
            f"No trained run for {config.experiment.name!r} under {runs}; run `make train` "
            "or pass --checkpoint"
        )
    summary = json.loads(summaries[-1].read_text(encoding="utf-8"))
    return Path(summaries[-1].parents[1] / summary["best_checkpoint"])


def load_checkpoint(
    path: Path, config: ProjectConfig, data: ArxivDataModule
) -> tuple[PaperClassifier, dict[str, Any]]:
    """Rebuild the model through Lightning's ``load_from_checkpoint`` and return it with metadata.

    ``data`` must be set up: the loss buffers (class weights, taxonomy matrix) are part of the
    checkpoint's state dict, so the module is rebuilt with the same inputs training used.
    Checkpoints are pickles; only load files produced by your own training runs.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    meta = ckpt.get(CHECKPOINT_KEY)
    if meta is None:
        raise ValueError(f"{path} lacks {CHECKPOINT_KEY!r} metadata; not a Trainer.fit checkpoint")
    saved, current = meta["config"], config.to_dict()
    for section in ("experiment", "model"):
        if saved[section] != current[section]:
            raise ValueError(
                f"Checkpoint {section} config differs from the requested experiment "
                f"{config.experiment.name!r}; pass the matching --experiment"
            )
    if data.label_maps != meta["label_maps"] or data.vocabulary != meta["vocabulary"]:
        raise ValueError(
            "Processed vocabulary/label maps differ from those used for training; "
            "re-run preprocessing and training together"
        )
    assert data.taxonomy is not None
    module = PaperLightningModule.load_from_checkpoint(
        path,
        map_location="cpu",
        weights_only=False,
        config=config,
        vocabulary=meta["vocabulary"],
        label_maps=meta["label_maps"],
        taxonomy=data.taxonomy,
        class_weights=data.class_weights,
        provenance=meta.get("provenance"),
    )
    return module.model.eval(), meta


def _write_json(path: Path, results: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Wrote %s", path)


def evaluate(
    config: ProjectConfig,
    root: Path,
    checkpoint: Path | None = None,
    embedder: str | None = None,
) -> Path:
    """Evaluate a trained checkpoint or a baseline embedder; never use random scores.

    Scores the held-out test split at every evaluation width ``d`` (the prefix ``[:d]``):
    category accuracy, top-3 accuracy, macro/micro F1, group accuracy and hierarchical
    consistency (when group/archive/category are all predicted), cosine retrieval of test
    papers against the train corpus, and k-means cluster quality. Widths with a trained head
    use it; every other width (all baseline widths, the untrained widths of an MRL model)
    uses a linear probe fitted on the train embeddings. Embedders narrower than a width skip it.

    Writes ``<results_dir>/<model>/metrics.json`` and logs to MLflow. For a checkpoint the
    metrics are also written to the run's ``results/`` directory, and that path is returned.
    """
    if embedder is not None and checkpoint is not None:
        raise ValueError("Pass either a checkpoint or an embedder, not both")
    text_model = build_embedder(embedder, config) if embedder is not None else None
    ckpt_path = None
    if text_model is None:
        ckpt_path = checkpoint or find_latest_checkpoint(root, config)
    exp, ev = config.experiment, config.evaluation

    data = ArxivDataModule(config, root)
    data.setup("test")
    if "test" not in data.datasets or len(data.datasets["test"]) == 0:
        raise FileNotFoundError(f"No cached test tensors in {data.paths.tensors('test')}")
    assert data.taxonomy is not None
    train_labels = collect_labels(data.datasets["train"])
    test_labels = collect_labels(data.datasets["test"])
    if not bool(test_labels.masks["category"].any()):
        raise ValueError("Test split has no samples with a category label")

    extraction: Extraction
    neural_meta: dict[str, Any] = {}
    if text_model is None:
        assert ckpt_path is not None
        device = torch.device(_DEVICES[config.training.device])
        model, meta = load_checkpoint(ckpt_path, config, data)
        model.to(device)
        extraction = extract_neural(
            model, data.test_dataloader(), data._loader("train", shuffle=False), device
        )
        levels = exp.head_levels
        dims = ev.dimensions if exp.representation == "matryoshka" else exp.active_dimensions
        model_name, family = exp.name, "neural"
        run_dir = ckpt_path.resolve().parents[1]
        neural_meta = {
            "experiment": exp.name,
            "representation": exp.representation,
            "hierarchy_aware": exp.hierarchy_aware,
            "checkpoint": str(ckpt_path.resolve().relative_to(run_dir)),
        }
        provenance = meta.get("provenance", {})
    else:
        extraction = extract_text(
            text_model,
            load_split_texts(data.paths, "train", expected=len(data.datasets["train"])),
            load_split_texts(data.paths, "test", expected=len(data.datasets["test"])),
        )
        levels, dims = LEVELS, ev.dimensions
        model_name, family = text_model.name, text_model.family
        provenance = {"split_sizes": {s: len(d) for s, d in data.datasets.items()}}

    ctx = ScoringContext(
        levels=levels,
        dimensions=dims,
        id_to_label={lvl: {i: n for n, i in m.items()} for lvl, m in data.label_maps.items()},
        taxonomy=data.taxonomy,
        num_categories=len(data.label_maps["category"]),
        retrieval_k=config.training.retrieval_k,
        seed=config.training.seed,
        probe_c=ev.probe_c,
        probe_max_iter=ev.probe_max_iter,
    )
    results: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model": model_name,
        "model_family": family,
        **neural_meta,
        "split": "test",
        "num_test_papers": int(extraction.test.size(0)),
        "num_labeled_test_papers": int(test_labels.masks["category"].sum()),
        "retrieval_corpus": {
            "split": "train",
            "num_papers": int(train_labels.masks["category"].sum()),
        },
        "clustering": {
            "split": "test",
            "algorithm": "kmeans",
            "k": "distinct labels present at each level",
            "seed": config.training.seed,
        },
        "latency_us_per_paper": extraction.latency_us_per_paper,
        "latency_device": extraction.device,
        "widths": score_widths(extraction, train_labels, test_labels, ctx),
        "provenance": provenance,
    }

    standard = root / ev.results_dir / model_name / "metrics.json"
    _write_json(standard, results)
    primary = standard
    if ckpt_path is not None:
        primary = ckpt_path.resolve().parents[1] / "results" / "metrics.json"
        _write_json(primary, results)
    save_embeddings(extraction, root / ev.embeddings_dir / model_name)
    log_to_mlflow(results, standard, root, config)
    return primary
```

- [ ] **Step 5: Run the evaluation tests**

Run: `uv run --locked pytest tests/test_evaluation.py tests/test_evaluate_pipeline.py -v`
Expected: all PASS. Known risks and fixes:
- `load_from_checkpoint` raises `TypeError: ... unexpected keyword 'weights_only'` -> check `inspect.signature(pl.LightningModule.load_from_checkpoint)` (PL 2.6.6 has `weights_only`; if a different PL is installed, drop the kwarg and load with `torch.serialization.add_safe_globals` or pin PL).
- `RuntimeError: Error(s) in loading state_dict` -> `class_weights` must be passed (already is); verify `data.class_weights` is non-empty in the test cache.
- `ConvergenceWarning` from sklearn is not an error; if pytest is configured with `-W error` anywhere, add a `filterwarnings` ignore entry in `pyproject.toml`.
- `test_evaluate_rejects_checkpoint_of_another_experiment` still needs `ValueError` matching `differs`: raised by `load_checkpoint` after `data.setup`.

---

### Task 8: CLI, Makefile, docs, full gate

**Files:**
- Modify: `src/arxiv_mrl/cli.py`, `Makefile`, `docs/02-architecture-and-benchmark.md`, spec file

- [ ] **Step 1: CLI** — in `src/arxiv_mrl/cli.py`:

Add the import next to the other `arxiv_mrl` imports (keep sorted):
```python
from arxiv_mrl.embeddings.registry import EMBEDDERS
```
After the `--checkpoint` argument add:
```python
    parser.add_argument(
        "--embedder",
        choices=EMBEDDERS,
        default=None,
        help="'evaluate' only: score a baseline embedder instead of a trained checkpoint",
    )
```
Replace
```python
        print(f"Metrics written to: {evaluate(config, root, args.checkpoint)}")
```
with
```python
        print(f"Metrics written to: {evaluate(config, root, args.checkpoint, args.embedder)}")
```
Also update the `--checkpoint` help to `"Explicit checkpoint for 'evaluate' (default: newest run of the experiment)"`.

- [ ] **Step 2: Makefile** — add `EMBEDDER ?=` next to `DOMAIN ?=` at the top, and replace the `evaluate` recipe with:

```make
evaluate:
	$(UV) run --locked arxiv-mrl evaluate --experiment "$(EXPERIMENT)" $(if $(EMBEDDER),--embedder $(EMBEDDER)) $(ARGS)
```
and add this line to the `help` echo block: `@echo "         EMBEDDER=tfidf_svd  (evaluate: bow_svd tfidf_svd w2v minilm instead of a checkpoint)"`.

- [ ] **Step 3: Check CLI tests still pass**

Run: `uv run --locked pytest tests/test_cli.py -v`
Expected: PASS. If a test calls `evaluate` through a mock with the old 3-argument signature, update it to expect `(config, root, checkpoint, embedder)`.

- [ ] **Step 4: Docs** — in `docs/02-architecture-and-benchmark.md` tick the baseline-encoders item:

```
- [x] Baseline Encoders Module: `Embedder` interface with BoW+SVD, TF-IDF+SVD, Word2Vec and HuggingFace MiniLM (`src/arxiv_mrl/embeddings/`); `evaluate()` scores them and the neural checkpoints at d ∈ {32, 64, 128, 256, 384, 512} (`make evaluate EMBEDDER=...`).
```

In the spec file `docs/superpowers/specs/2026-10-26-embedding-extraction-evaluate-mlflow-design.md`: change the Word2Vec line to "gensim, mean-pooled tokens, trained directly at 512-d"; change "Embeddings are L2-normalised and cached as `.npy`" to "...written as `.npy` artifacts (no read-back cache)"; change the tracking bullet to "calls `mlflow.log_metrics` once with names `test/d{d}/...`".

- [ ] **Step 5: Format and run the full gate**

Run: `make format && make check`
Expected: ruff clean, `mypy` "Success: no issues found", all tests pass. Likely mypy fixes:
- `np.ndarray[Any, Any]` in tests is not type-checked (tests are outside `files`).
- If mypy flags `predicted_paths(... ctx.id_to_label ...)` (Mapping vs dict), widen the parameter annotation in `evaluation/metrics.py` to `Mapping[str, Mapping[int, str]]`.
- If mypy flags `torch.from_numpy(embedder.encode(...))`, it is fine: `NDArray[np.float32]` is accepted.
- `evaluator.py` calls `data._loader` (private, as the old code did) — leave as is.

- [ ] **Step 6: Smoke the CLI help**

Run: `uv run --locked arxiv-mrl evaluate --help | grep -A2 embedder`
Expected: shows `--embedder {bow_svd,tfidf_svd,w2v,minilm}`.

- [ ] **Step 7 (only if the user asks to commit): Commit**

```bash
git add configs/evaluation.yaml src/arxiv_mrl/embeddings src/arxiv_mrl/evaluation src/arxiv_mrl/utils/config.py src/arxiv_mrl/cli.py Makefile docs tests
git commit -m "feat(evaluation): embedding extraction, evaluate() for baselines and MRL, MLflow logging"
```

---

## Self-Review

**Spec coverage:** Embedder interface + 4 baselines (Task 2); `load_from_checkpoint` (Task 7); widths incl. 384 via `evaluation.dimensions` + probe fallback and `classifier` field (Tasks 1, 5, 7); linear probes for baselines (Task 4); Macro/Micro-F1, Top-1/Top-3, hierarchical consistency, retrieval (Task 5); `outputs/results/<model>/metrics.json` + per-run copy, schema v2 (Task 7); `mlflow.log_metrics` (Task 6); `.npy` artifacts (Tasks 5, 7); unit tests for extraction and metrics (Tasks 2-7); `make check` (Task 8). Deviations are listed under Conventions.

**Placeholder scan:** none; all code steps contain full code.

**Type consistency:** `Extraction(train, test, head_preds, head_topk, latency_us_per_paper, device)` is constructed positionally in tests exactly in that order; `ScoringContext` fields match between `scoring.py`, `test_scoring.py` and `evaluator.py`; `fit_predict_probe(train_x, train_y, train_mask, test_x, *, top_k, c, max_iter, seed)` matches its callers; `load_split_texts(paths, split, *, expected)` matches; `log_to_mlflow(results, artifact, root, config)` matches; `evaluate(config, root, checkpoint, embedder)` matches the CLI call.
