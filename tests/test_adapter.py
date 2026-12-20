"""Embedding adapters: PCA-initialised model, experiment widths, training and config wiring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from arxiv_mrl.benchmark.config import parse_benchmark_config
from arxiv_mrl.benchmark.embedding_store import EmbeddingSet, build_embedding_set
from arxiv_mrl.data.taxonomy import Taxonomy, TaxonomyNode
from arxiv_mrl.models.adapter import EmbeddingAdapter
from arxiv_mrl.training.adapter import (
    AdapterSettings,
    adapter_experiment,
    adapter_settings,
    train_adapter,
    train_subset,
)
from arxiv_mrl.utils.config import load_config

REPO = Path(__file__).resolve().parents[1]
NODES = [
    TaxonomyNode("g:cs", "group", None),
    TaxonomyNode("g:physics", "group", None),
    TaxonomyNode("a:astro-ph", "archive", "g:physics"),
    TaxonomyNode("cs.LG", "category", "g:cs"),
    TaxonomyNode("cs.AI", "category", "g:cs"),
    TaxonomyNode("astro-ph.CO", "category", "a:astro-ph"),
    TaxonomyNode("astro-ph.GA", "category", "a:astro-ph"),
    TaxonomyNode("gr-qc", "category", "g:physics"),
]
LABEL_MAPS = {
    "group": {"g:cs": 0, "g:physics": 1},
    "archive": {"a:astro-ph": 0},
    "category": {"cs.LG": 0, "cs.AI": 1, "astro-ph.CO": 2, "astro-ph.GA": 3, "gr-qc": 4},
}
GROUP = np.array([0, 0, 1, 1, 1])
ARCHIVE = np.array([0, 0, 0, 0, 0])
ARCHIVE_VALID = np.array([False, False, True, True, False])
DIM = 16


def _split(rng: np.random.Generator, n: int, centers: np.ndarray):
    y = rng.integers(0, 5, n)
    x = (centers[y] + 0.5 * rng.normal(size=(n, DIM))).astype(np.float32)
    targets = {
        "group": torch.from_numpy(GROUP[y]),
        "archive": torch.from_numpy(ARCHIVE[y]),
        "category": torch.from_numpy(y),
    }
    masks = {
        "group": torch.ones(n, dtype=torch.bool),
        "archive": torch.from_numpy(ARCHIVE_VALID[y]),
        "category": torch.ones(n, dtype=torch.bool),
    }
    return x, {"targets": targets, "masks": masks}


@pytest.fixture(scope="module")
def problem():  # noqa: ANN201
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(5, DIM)) * 2
    parts = {s: _split(rng, n, centers) for s, n in (("train", 300), ("val", 80), ("test", 80))}
    base = EmbeddingSet(
        "base",
        parts["train"][0],
        parts["val"][0],
        parts["test"][0],
        nested=False,
        family="neural",
    )
    targets = {s: parts[s][1] for s in parts}
    weights = {level: torch.ones(len(m)) for level, m in LABEL_MAPS.items()}
    return base, targets, weights


def test_adapter_starts_at_pca_prefix_with_identity_residual() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, DIM)) @ rng.normal(size=(DIM, DIM))
    adapter = EmbeddingAdapter(DIM, hidden_dim=8)
    adapter.init_from_pca(x)
    from sklearn.decomposition import PCA

    expected = PCA(n_components=DIM, svd_solver="full").fit_transform(x)
    adapter.eval()
    with torch.no_grad():
        out = adapter(torch.from_numpy(x.astype(np.float32))).numpy()
    np.testing.assert_allclose(out, expected, atol=1e-3)


def test_adapter_never_widens_the_input() -> None:
    with pytest.raises(ValueError, match="out_dim"):
        EmbeddingAdapter(8, 16)


def test_adapter_experiment_retargets_widths() -> None:
    mrl = adapter_experiment(load_config(REPO, "mrl").experiment, 384)
    assert mrl.active_dimensions == (32, 64, 128, 256, 384)
    assert mrl.dimension_weights == {d: 1.0 for d in mrl.active_dimensions}
    fixed = adapter_experiment(load_config(REPO, "hierarchical").experiment, 384)
    assert fixed.active_dimensions == (384,)


def test_adapter_settings_reject_unknown_params() -> None:
    assert adapter_settings({"seed": 3}).seed == 3
    with pytest.raises(ValueError, match="Unknown adapter params"):
        adapter_settings({"sead": 3})


@pytest.mark.parametrize("experiment", ["baseline", "mrl", "hierarchical", "hierarchy_mrl"])
def test_train_adapter_runs_every_experiment(experiment: str, problem) -> None:  # noqa: ANN001
    base, targets, weights = problem
    exp = load_config(REPO, experiment).experiment
    settings = AdapterSettings(hidden_dim=16, max_epochs=6, batch_size=64, patience=3)
    embedded, report = train_adapter(
        base, targets, exp, Taxonomy(NODES), LABEL_MAPS, weights, settings
    )
    assert {s: embedded[s].shape for s in embedded} == {
        "train": (300, DIM),
        "val": (80, DIM),
        "test": (80, DIM),
    }
    assert all(np.isfinite(v).all() for v in embedded.values())
    assert report["dimensions"][-1] == DIM
    again, _ = train_adapter(base, targets, exp, Taxonomy(NODES), LABEL_MAPS, weights, settings)
    np.testing.assert_allclose(again["test"], embedded["test"], atol=1e-5)


def _config(embedders: list[dict]):  # noqa: ANN202
    return parse_benchmark_config(
        {
            "dimensions": [32],
            "seeds": [0],
            "embedders": embedders,
            "classifiers": [{"name": "logreg"}],
        }
    )


def test_adapter_embedder_spec_parses() -> None:
    cfg = _config(
        [{"name": "adapter:minilm:hierarchy_mrl", "label": "a_s0", "params": {"seed": 1}}]
    )
    spec = cfg.embedders[0]
    assert spec.is_adapter and spec.family == "adapters"
    assert (spec.adapter_base, spec.adapter_experiment) == ("minilm", "hierarchy_mrl")
    assert _config([{"name": "adapter:minilm:mrl"}]).embedders[0].label == "adapt_minilm_mrl"
    with pytest.raises(ValueError, match="adapter:<base>:<experiment>"):
        _config([{"name": "adapter:minilm"}])


def test_bench_embed_reports_a_missing_base_embedding(tmp_path: Path) -> None:
    """`bench embed` trains adapters itself; without the base embedding it skips (FileNotFound)."""
    cfg = _config([{"name": "adapter:minilm:mrl"}])
    with pytest.raises(FileNotFoundError, match="Base embeddings 'minilm'"):
        build_embedding_set(cfg.embedders[0], load_config(REPO, "baseline"), tmp_path, tmp_path)


def test_tied_heads_and_extra_losses_train(problem) -> None:  # noqa: ANN001
    base, targets, weights = problem
    exp = load_config(REPO, "hierarchy_mrl").experiment
    settings = AdapterSettings(
        hidden_dim=16, max_epochs=4, batch_size=64, patience=3,
        tied_heads=True, contrastive=0.5, preserve=1.0,
    )
    embedded, report = train_adapter(
        base, targets, exp, Taxonomy(NODES), LABEL_MAPS, weights, settings
    )
    assert embedded["test"].shape == (80, DIM) and np.isfinite(embedded["test"]).all()
    assert report["best_epoch"] >= 0


def test_tied_prototypes_share_ancestors() -> None:
    from arxiv_mrl.models.adapter import TiedPrototypeHeads

    heads = TiedPrototypeHeads((4, 8), Taxonomy(NODES), LABEL_MAPS, ("group", "archive", "category"))
    protos = heads.prototypes()
    assert protos["category"].shape == (5, 8) and protos["archive"].shape == (1, 8)
    with torch.no_grad():
        heads.group.copy_(torch.ones_like(heads.group) * 5)
    # cs.LG and cs.AI differ only by their leaf: the shared group prototype dominates both
    p = heads.prototypes()["category"]
    assert torch.allclose(p[0] - heads.leaf[0], p[1] - heads.leaf[1])


def test_hierarchical_contrastive_prefers_clustered_embeddings() -> None:
    import torch.nn.functional as F

    from arxiv_mrl.training.adapter_losses import hierarchical_contrastive

    y = torch.tensor([0, 0, 1, 1])
    t = {"group": y, "archive": y, "category": y}
    m = {k: torch.ones(4, dtype=torch.bool) for k in t}
    w = {"group": 0.25, "archive": 0.5, "category": 1.0}
    good = F.normalize(torch.tensor([[1.0, 0], [1, 0.1], [0, 1], [0.1, 1]]), dim=-1)
    bad = F.normalize(torch.tensor([[1.0, 0], [0, 1], [1, 0.1], [0.1, 1]]), dim=-1)
    assert hierarchical_contrastive(good, t, m, w, 0.1) < hierarchical_contrastive(bad, t, m, w, 0.1)


def test_train_subset_is_seeded_sorted_and_validated() -> None:
    rows = train_subset(1000, 0.1, seed=3)
    assert len(rows) == 100 and rows.tolist() == sorted(set(rows.tolist()))
    assert torch.equal(rows, train_subset(1000, 0.1, seed=3))
    assert not torch.equal(rows, train_subset(1000, 0.1, seed=4))
    assert torch.equal(train_subset(50, 1.0, seed=0), torch.arange(50))
    with pytest.raises(ValueError, match="train_fraction"):
        train_subset(10, 0.0, seed=0)


def test_adapter_trained_on_a_train_fraction_still_embeds_every_row(problem) -> None:  # noqa: ANN001
    base, targets, weights = problem
    exp = load_config(REPO, "hierarchy_mrl").experiment
    settings = AdapterSettings(
        hidden_dim=16, max_epochs=4, batch_size=32, patience=3, train_fraction=0.25
    )
    embedded, _ = train_adapter(base, targets, exp, Taxonomy(NODES), LABEL_MAPS, weights, settings)
    assert embedded["train"].shape == (300, DIM)
    full = AdapterSettings(hidden_dim=16, max_epochs=4, batch_size=32, patience=3)
    other, _ = train_adapter(base, targets, exp, Taxonomy(NODES), LABEL_MAPS, weights, full)
    assert not np.allclose(embedded["test"], other["test"])
