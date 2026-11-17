"""Encoder, heads, loss, metrics and end-to-end Lightning training on a synthetic cache."""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import pytest
import torch

from arxiv_mrl.data.dataset import PaperBatch, collate_fn
from arxiv_mrl.data.taxonomy import Taxonomy, TaxonomyNode
from arxiv_mrl.evaluation.metrics import classification_metrics, hierarchical_consistency
from arxiv_mrl.models.classification_heads import ClassificationHeads
from arxiv_mrl.models.encoder import BiGRUAttentionEncoder
from arxiv_mrl.models.mrl import PaperClassifier
from arxiv_mrl.training.losses import ClassificationLoss
from arxiv_mrl.training.trainer import Trainer
from arxiv_mrl.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]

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
# (group, archive, category, archive_valid) per category index
PATHS = {0: (0, 0, False), 1: (0, 0, False), 2: (1, 0, True), 3: (1, 0, True), 4: (1, 0, False)}
VOCAB_SIZE = 40


@pytest.fixture(scope="module")
def taxonomy() -> Taxonomy:
    return Taxonomy(NODES)


def _config(experiment: str = "hierarchy_mrl"):  # noqa: ANN202
    cfg = load_config(REPO_ROOT, experiment)
    model = dataclasses.replace(cfg.model, token_embedding_dim=16, dropout=0.0)
    training = dataclasses.replace(
        cfg.training, epochs=2, batch_size=8, num_workers=0, device="cpu"
    )
    return dataclasses.replace(cfg, model=model, training=training)


def _example(category: int, length: int, seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    group, archive, archive_valid = PATHS[category]
    return {
        "token_ids": torch.randint(2, VOCAB_SIZE, (length,), generator=gen),
        "attention_mask": torch.ones(length, dtype=torch.bool),
        "targets": {
            "group": torch.tensor(group),
            "archive": torch.tensor(archive),
            "category": torch.tensor(category),
        },
        "target_mask": {
            "group": torch.tensor(True),
            "archive": torch.tensor(archive_valid),
            "category": torch.tensor(True),
        },
        "pos_bow": torch.zeros(0),
    }


def _batch(n: int = 10) -> PaperBatch:
    return collate_fn([_example(i % 5, 5 + i % 4, i) for i in range(n)])  # type: ignore[arg-type]


def test_encoder_shape_and_padding_invariance() -> None:
    cfg = _config()
    encoder = BiGRUAttentionEncoder(cfg.model, VOCAB_SIZE).eval()
    tokens = torch.randint(2, VOCAB_SIZE, (1, 6))
    padded = torch.cat([tokens, torch.zeros(1, 4, dtype=torch.long)], dim=1)
    mask = torch.arange(10).unsqueeze(0) < 6
    with torch.no_grad():
        short = encoder(tokens, torch.ones_like(tokens, dtype=torch.bool))
        long = encoder(padded, mask)
    assert short.shape == (1, 512)
    torch.testing.assert_close(short, long, atol=1e-5, rtol=1e-4)


def test_encoder_rejects_fully_masked_sequence() -> None:
    encoder = BiGRUAttentionEncoder(_config().model, VOCAB_SIZE)
    with pytest.raises(ValueError, match="at least one"):
        encoder(torch.ones(1, 3, dtype=torch.long), torch.zeros(1, 3, dtype=torch.bool))


def test_classifier_logit_shapes_and_normalized_prefixes() -> None:
    cfg = _config()
    dims = cfg.experiment.active_dimensions
    counts = {level: len(LABEL_MAPS[level]) for level in cfg.experiment.head_levels}
    model = PaperClassifier(
        BiGRUAttentionEncoder(cfg.model, VOCAB_SIZE), ClassificationHeads(dims, counts), dims
    )
    batch = _batch()
    logits = model(batch["token_ids"], batch["attention_mask"])
    assert set(logits) == set(dims)
    for dim in dims:
        for level, count in counts.items():
            assert logits[dim][level].shape == (10, count)
    prefixes = model.prefixes(model.embed(batch["token_ids"], batch["attention_mask"]))
    for dim, vec in prefixes.items():
        assert vec.shape == (10, dim)
        torch.testing.assert_close(vec.norm(dim=-1), torch.ones(10))


def test_classifier_rejects_mismatched_heads() -> None:
    cfg = _config()
    heads = ClassificationHeads((32, 64), {"category": 5})
    with pytest.raises(ValueError, match="match"):
        PaperClassifier(BiGRUAttentionEncoder(cfg.model, VOCAB_SIZE), heads, (32, 64, 128))


def test_loss_masks_missing_levels_and_survives_zero_valid_targets(taxonomy: Taxonomy) -> None:
    cfg = _config()
    loss_fn = ClassificationLoss(cfg.experiment, taxonomy, label_maps=LABEL_MAPS)
    batch = _batch()
    batch["target_mask"]["archive"][:] = False
    logits = {
        d: {lvl: torch.randn(10, len(LABEL_MAPS[lvl]), requires_grad=True) for lvl in LABEL_MAPS}
        for d in cfg.experiment.active_dimensions
    }
    total = loss_fn(logits, batch)
    assert torch.isfinite(total)
    total.backward()
    for per_level in logits.values():
        assert per_level["archive"].grad is not None
        assert float(per_level["archive"].grad.abs().sum()) == 0.0
        assert float(per_level["category"].grad.abs().sum()) > 0.0


def test_hierarchy_term_vanishes_when_group_logits_match_projection(taxonomy: Taxonomy) -> None:
    cfg = _config()
    loss_fn = ClassificationLoss(cfg.experiment, taxonomy, label_maps=LABEL_MAPS)
    batch = _batch()
    cat_logits = torch.randn(10, 5)
    projected = torch.softmax(cat_logits, dim=-1) @ loss_fn._cat_to_group()
    per_level = {
        "category": cat_logits,
        "group": torch.log(projected),
        "archive": torch.randn(10, 1),
    }
    assert float(loss_fn._hierarchy_term(per_level, batch)) == pytest.approx(0.0, abs=1e-5)
    per_level["group"] = torch.randn(10, 2) * 3
    assert float(loss_fn._hierarchy_term(per_level, batch)) > 0.01


def test_flat_experiment_has_no_hierarchy_term(taxonomy: Taxonomy) -> None:
    cfg = _config("mrl")
    loss_fn = ClassificationLoss(cfg.experiment, taxonomy, label_maps=LABEL_MAPS)
    batch = _batch()
    logits = {d: {"category": torch.randn(10, 5)} for d in cfg.experiment.active_dimensions}
    out = loss_fn.compute(logits, batch)
    assert set(out.components) == {"ce_category"}


def test_dimension_weights_are_normalized(taxonomy: Taxonomy) -> None:
    cfg = _config("mrl")
    weights = {d: (3.0 if d == 32 else 1.0) for d in cfg.experiment.active_dimensions}
    experiment = dataclasses.replace(cfg.experiment, dimension_weights=weights)
    loss_fn = ClassificationLoss(experiment, taxonomy, label_maps=LABEL_MAPS)
    batch = _batch()
    logits = {d: {"category": torch.randn(10, 5)} for d in experiment.active_dimensions}
    per_dim = {
        d: float(torch.nn.functional.cross_entropy(v["category"], batch["targets"]["category"]))
        for d, v in logits.items()
    }
    expected = sum(weights[d] * per_dim[d] for d in per_dim) / sum(weights.values())
    assert float(loss_fn(logits, batch)) == pytest.approx(expected, rel=1e-5)


def test_classification_metrics_known_values() -> None:
    preds = torch.tensor([0, 0, 1, 2, 2, 2])
    targets = torch.tensor([0, 1, 1, 2, 2, 0])
    result = classification_metrics(preds, targets, num_classes=4)
    assert result["accuracy"] == pytest.approx(4 / 6)
    assert result["micro_f1"] == result["accuracy"]
    # class0: tp1 fp1 fn1 -> .5; class1: tp1 fn1 -> 2/3; class2: tp2 fp1 -> .8; class3 unsupported
    assert result["macro_f1"] == pytest.approx((0.5 + 2 / 3 + 0.8) / 3)
    assert result["num_supported_classes"] == 3


def test_classification_metrics_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        classification_metrics(torch.tensor([5]), torch.tensor([0]), num_classes=3)
    with pytest.raises(ValueError):
        classification_metrics(torch.tensor([]), torch.tensor([]), num_classes=3)


def test_hierarchical_consistency(taxonomy: Taxonomy) -> None:
    paths = [
        ("g:cs", "cs.LG"),  # legal, no archive
        ("g:physics", "a:astro-ph", "astro-ph.CO"),  # legal
        ("g:cs", "a:astro-ph", "astro-ph.CO"),  # wrong group
        ("g:physics", "astro-ph.CO"),  # archive missing though the category has one
    ]
    assert hierarchical_consistency(paths, taxonomy) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        hierarchical_consistency([], taxonomy)


def test_model_can_overfit_one_batch(taxonomy: Taxonomy) -> None:
    torch.manual_seed(0)
    cfg = _config()
    dims = cfg.experiment.active_dimensions
    counts = {level: len(LABEL_MAPS[level]) for level in cfg.experiment.head_levels}
    model = PaperClassifier(
        BiGRUAttentionEncoder(cfg.model, VOCAB_SIZE), ClassificationHeads(dims, counts), dims
    )
    loss_fn = ClassificationLoss(cfg.experiment, taxonomy, label_maps=LABEL_MAPS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    batch = _batch()
    first = float(loss_fn(model(batch["token_ids"], batch["attention_mask"]), batch))
    for _ in range(80):
        optimizer.zero_grad()
        loss = loss_fn(model(batch["token_ids"], batch["attention_mask"]), batch)
        loss.backward()
        optimizer.step()
    assert float(loss) < 0.3 * first


def _write_cache(root: Path) -> None:
    shutil.copytree(REPO_ROOT / "configs", root / "configs")
    interim = root / "data" / "interim"
    interim.mkdir(parents=True)
    (interim / "taxonomy.json").write_text(
        json.dumps(
            {
                "source": "test",
                "version": "t1",
                "nodes": [dataclasses.asdict(n) for n in NODES],
            }
        ),
        encoding="utf-8",
    )
    processed = root / "data" / "processed"
    processed.mkdir(parents=True)
    (processed / "vocabulary.txt").write_text(
        "100\n" + "".join(f"w{i};5;5\n" for i in range(VOCAB_SIZE - 2)), encoding="utf-8"
    )
    (processed / "label_maps.json").write_text(json.dumps(LABEL_MAPS), encoding="utf-8")
    (processed / "manifest.jsonl").write_text("{}\n", encoding="utf-8")
    for split, size in (("train", 40), ("val", 10), ("test", 10)):
        out = processed / "tensors" / split
        out.mkdir(parents=True)
        for i in range(size):
            torch.save(_example(i % 5, 5 + i % 4, i + 100), out / f"{i}.pt")


def test_trainer_fit_end_to_end(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    cfg = load_config(tmp_path, "hierarchy_mrl")
    cfg = dataclasses.replace(
        cfg,
        model=dataclasses.replace(cfg.model, token_embedding_dim=16),
        training=dataclasses.replace(
            cfg.training, epochs=2, batch_size=8, num_workers=0, device="cpu"
        ),
    )
    best = Trainer(cfg).fit(tmp_path)

    run = best.parents[1]
    assert best.exists() and (run / "checkpoints" / "last.ckpt").exists()
    summary = json.loads((run / "results" / "fit_summary.json").read_text(encoding="utf-8"))
    assert summary["monitor"] == "val/macro_f1"
    assert summary["epochs_run"] == 2
    assert summary["provenance"]["taxonomy_version"] == "t1"
    metrics_csv = run / "logs" / "csv" / "metrics.csv"
    assert metrics_csv.exists()
    header = metrics_csv.read_text(encoding="utf-8").splitlines()[0].split(",")
    keys = ("macro_f1", "collapsed_group_accuracy", "group_accuracy", "hierarchical_consistency")
    for key in keys:
        assert f"val/d512/{key}" in header and f"val/{key}" in header

    ckpt = torch.load(best, map_location="cpu", weights_only=False)
    meta = ckpt["arxiv_mrl"]
    assert meta["label_maps"] == LABEL_MAPS
    assert meta["config"]["experiment"]["name"] == "hierarchy_mrl"
    assert len(meta["vocabulary"]) == VOCAB_SIZE
    assert {"torch", "python", "numpy"} <= set(meta["rng_state"])
    assert "optimizer_states" in ckpt and ckpt["epoch"] >= 0


def test_trainer_fit_missing_inputs_creates_no_run(tmp_path: Path) -> None:
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    with pytest.raises(FileNotFoundError, match="make preprocess"):
        Trainer(load_config(tmp_path, "baseline")).fit(tmp_path)
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("model_file", ["model", "model_transformer"])
def test_classifier_builds_and_runs_for_each_encoder(model_file: str) -> None:
    from arxiv_mrl.training.module import build_classifier

    cfg = load_config(REPO_ROOT, "hierarchy_mrl", model=model_file)
    cfg = dataclasses.replace(
        cfg,
        model=dataclasses.replace(cfg.model, hidden_dim=32, token_embedding_dim=16, dropout=0.0),
    )
    counts = {level: len(LABEL_MAPS[level]) for level in cfg.experiment.head_levels}
    model = build_classifier(cfg, VOCAB_SIZE, counts)
    batch = _batch()
    logits = model(batch["token_ids"], batch["attention_mask"])
    assert set(logits) == set(cfg.experiment.active_dimensions)


def test_trainer_applies_warmup_cosine_schedule(tmp_path: Path) -> None:
    import csv

    _write_cache(tmp_path)
    cfg = load_config(tmp_path, "baseline")
    cfg = dataclasses.replace(
        cfg,
        model=dataclasses.replace(cfg.model, token_embedding_dim=16),
        training=dataclasses.replace(
            cfg.training,
            epochs=4,
            batch_size=4,
            num_workers=0,
            device="cpu",
            lr_schedule="cosine",
            warmup_ratio=0.1,
        ),
    )
    best = Trainer(cfg).fit(tmp_path)
    rows = list(csv.DictReader((best.parents[1] / "logs" / "csv" / "metrics.csv").open()))
    lrs = [float(r["lr-AdamW/pg1"]) for r in rows if r.get("lr-AdamW/pg1")]
    base = cfg.training.learning_rate
    assert len(lrs) >= 4
    assert lrs[0] < base  # still warming up
    assert max(lrs) > 0.8 * base  # logged sparsely, so only near the peak is observable
    assert lrs[-1] < 0.2 * base  # decayed by the end
