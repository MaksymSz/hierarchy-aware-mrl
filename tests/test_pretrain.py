"""Contrastive pre-training: augmentation, InfoNCE, the pretrain stage and fine-tuning hand-off."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import torch
from test_training import _write_cache

from arxiv_mrl.evaluation.evaluator import evaluate
from arxiv_mrl.training.datamodule import CachedTensorDataset
from arxiv_mrl.training.losses import ContrastiveLoss, info_nce
from arxiv_mrl.training.pretrain import (
    UNK_ID,
    ContrastiveViewDataset,
    Pretrainer,
    collate_views,
    crop_pair,
    find_latest_pretrain_checkpoint,
    load_pretrained_encoder_state,
    make_views,
    perturb_tokens,
)
from arxiv_mrl.training.trainer import Trainer
from arxiv_mrl.utils.config import PretrainConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cfg(root: Path, experiment: str = "mrl", *, freeze: int = 0, epochs: int = 2):  # noqa: ANN202
    cfg = load_config(root, experiment)
    return dataclasses.replace(
        cfg,
        model=dataclasses.replace(cfg.model, token_embedding_dim=16),
        training=dataclasses.replace(
            cfg.training, epochs=epochs, batch_size=8, num_workers=0, device="cpu"
        ),
        pretrain=dataclasses.replace(
            cfg.pretrain, epochs=2, batch_size=8, finetune_freeze_epochs=freeze
        ),
    )


def _is_contiguous(view: torch.Tensor, tokens: torch.Tensor) -> bool:
    start = int(view[0]) - int(tokens[0])
    return torch.equal(view, tokens[start : start + view.numel()])


def _plain(**overrides: float) -> PretrainConfig:
    """Config with every perturbation off, so only cropping acts."""
    base = dict(token_dropout=0.0, token_mask=0.0, shuffle_window=0, disjoint_prob=0.0)
    return dataclasses.replace(PretrainConfig(), **{**base, **overrides})


def test_crops_are_contiguous_and_respect_ratio_bounds() -> None:
    tokens = torch.arange(2, 102)
    cfg = _plain(crop_min_ratio=0.3, crop_max_ratio=0.8)
    gen = torch.Generator().manual_seed(0)
    for _ in range(100):
        for view in crop_pair(tokens, cfg, gen):
            assert 30 <= view.numel() <= 80
            assert _is_contiguous(view, tokens)


def test_disjoint_crops_never_overlap_and_always_fit() -> None:
    cfg = _plain(crop_min_ratio=0.6, crop_max_ratio=1.0, disjoint_prob=1.0)  # sizes force shrinking
    gen = torch.Generator().manual_seed(1)
    for length in (2, 3, 7, 40):
        tokens = torch.arange(2, 2 + length)
        for _ in range(50):
            a, b = crop_pair(tokens, cfg, gen)
            assert a.numel() >= 1 and b.numel() >= 1
            assert set(a.tolist()).isdisjoint(b.tolist())


def test_independent_crops_can_overlap() -> None:
    cfg = _plain(crop_min_ratio=0.8, crop_max_ratio=0.8, disjoint_prob=0.0)
    tokens = torch.arange(2, 52)
    a, b = crop_pair(tokens, cfg, torch.Generator().manual_seed(0))
    assert set(a.tolist()) & set(b.tolist())


def test_perturbation_rates_and_content() -> None:
    tokens = torch.arange(2, 2002)
    gen = torch.Generator().manual_seed(0)
    cfg = dataclasses.replace(PretrainConfig(), token_dropout=0.2, token_mask=0.1, shuffle_window=3)
    out = perturb_tokens(tokens, cfg, gen)
    assert 0.75 * 2000 < out.numel() < 0.85 * 2000
    assert 0.07 < (out == UNK_ID).float().mean() < 0.13
    kept = out[out != UNK_ID]
    assert set(kept.tolist()) <= set(tokens.tolist())


def test_local_shuffle_permutes_only_within_windows() -> None:
    tokens = torch.arange(2, 14)
    cfg = _plain(shuffle_window=3)
    for seed in range(20):
        out = perturb_tokens(tokens, cfg, torch.Generator().manual_seed(seed))
        for start in range(0, 12, 3):
            assert sorted(out[start : start + 3].tolist()) == tokens[start : start + 3].tolist()


def test_views_always_keep_a_token_and_are_seeded() -> None:
    cfg = dataclasses.replace(PretrainConfig(), token_dropout=0.9, token_mask=0.05)
    for length in (1, 2, 6):
        tokens = torch.arange(2, 2 + length)
        for seed in range(20):
            for view in make_views(tokens, cfg, torch.Generator().manual_seed(seed)):
                assert view.numel() >= 1
    tokens = torch.arange(2, 40)
    a = make_views(tokens, PretrainConfig(), torch.Generator().manual_seed(7))
    b = make_views(tokens, PretrainConfig(), torch.Generator().manual_seed(7))
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    assert torch.equal(make_views(torch.tensor([5]), PretrainConfig())[0], torch.tensor([5]))


def test_default_views_are_much_harder_than_a_light_crop() -> None:
    """Token overlap between the two views of a paper must drop with the stronger recipe."""
    tokens = torch.arange(2, 202)

    def mean_overlap(cfg: PretrainConfig) -> float:
        gen = torch.Generator().manual_seed(0)
        scores = []
        for _ in range(200):
            a, b = make_views(tokens, cfg, gen)
            kept = (set(a.tolist()) & set(b.tolist())) - {UNK_ID}
            scores.append(len(kept) / max(1, min(a.numel(), b.numel())))
        return sum(scores) / len(scores)

    light = _plain(crop_min_ratio=0.6, crop_max_ratio=0.6, token_dropout=0.1)
    assert mean_overlap(PretrainConfig()) < 0.6 * mean_overlap(light)


def test_info_nce_prefers_aligned_views() -> None:
    torch.manual_seed(0)
    z = torch.nn.functional.normalize(torch.randn(16, 8), dim=-1)
    loss_aligned, acc_aligned = info_nce(z, z, 0.1)
    noise = torch.nn.functional.normalize(torch.randn(16, 8), dim=-1)
    loss_random, _ = info_nce(z, noise, 0.1)
    assert acc_aligned == 1.0
    assert loss_aligned < loss_random


def test_contrastive_loss_covers_every_width_and_normalizes_weights() -> None:
    cfg = load_config(REPO_ROOT, "mrl")
    loss_fn = ContrastiveLoss(cfg.experiment, temperature=0.1)
    out = loss_fn.compute(torch.randn(6, 512), torch.randn(6, 512))
    assert {f"d{d}/loss" for d in cfg.experiment.active_dimensions} <= set(out.components)
    mean = sum(out.components[f"d{d}/loss"] for d in cfg.experiment.active_dimensions) / 5
    torch.testing.assert_close(out.total.detach(), mean)
    with pytest.raises(ValueError, match="at least 2"):
        loss_fn.compute(torch.randn(1, 512), torch.randn(1, 512))


def test_view_dataset_is_seeded_for_validation_and_random_for_training(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    base = CachedTensorDataset(tmp_path / "data" / "processed" / "tensors" / "train")
    cfg = PretrainConfig()
    seeded = ContrastiveViewDataset(base, cfg, seed=1)
    assert torch.equal(seeded[3]["view1"], seeded[3]["view1"])
    assert torch.equal(seeded[3]["view2"], seeded[3]["view2"])
    fresh = ContrastiveViewDataset(base, cfg, seed=None)
    assert any(not torch.equal(fresh[0]["view1"], fresh[0]["view1"]) for _ in range(20))


def test_collate_views_pads_with_masks() -> None:
    batch = collate_views(
        [
            {"view1": torch.tensor([2, 3, 4]), "view2": torch.tensor([2])},
            {"view1": torch.tensor([5]), "view2": torch.tensor([6, 7])},
        ]
    )
    assert batch["token_ids1"].shape == (2, 3) and batch["token_ids2"].shape == (2, 2)
    assert batch["mask1"].tolist() == [[True, True, True], [True, False, False]]
    assert batch["token_ids1"][1].tolist() == [5, 0, 0]


def test_pretrain_then_finetune_end_to_end(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_cache(tmp_path)
    cfg = _cfg(tmp_path, freeze=2)  # encoder frozen for the whole fine-tuning run
    best_pre = Pretrainer(cfg).fit(tmp_path)

    run = best_pre.parents[1]
    assert run.parent.name == "pretrain-mrl"
    summary = json.loads((run / "results" / "fit_summary.json").read_text(encoding="utf-8"))
    assert summary["stage"] == "pretrain" and summary["monitor"] == "val/loss"
    assert find_latest_pretrain_checkpoint(tmp_path, cfg) == best_pre

    ckpt = torch.load(best_pre, map_location="cpu", weights_only=False)
    assert ckpt["arxiv_mrl"]["stage"] == "pretrain"
    assert not any(k.startswith("heads.") or k.startswith("model.") for k in ckpt["state_dict"])

    with caplog.at_level("INFO", logger="arxiv_mrl.training.trainer"):
        best_ft = Trainer(cfg).fit(tmp_path, init_from=best_pre)
    assert any("Pre-trained backbone:" in m and str(best_pre) in m for m in caplog.messages), (
        caplog.messages
    )
    ft = torch.load(best_ft, map_location="cpu", weights_only=False)
    assert ft["arxiv_mrl"]["provenance"]["init_from"] == str(best_pre)
    pretrained = {k.removeprefix("encoder."): v for k, v in ckpt["state_dict"].items()}
    for name, value in pretrained.items():
        assert torch.equal(ft["state_dict"][f"model.encoder.{name}"], value), name

    metrics = json.loads(evaluate(cfg, tmp_path, best_ft).read_text(encoding="utf-8"))
    assert metrics["provenance"]["init_from"] == str(best_pre)

    # the pre-trained backbone alone is evaluated with probes, named after its pretrain run
    out = evaluate(cfg, tmp_path, pretrained="latest", plots=False)
    assert out == run / "results" / "metrics.json"
    pre_metrics = json.loads(out.read_text(encoding="utf-8"))
    assert pre_metrics["model"] == "pretrain-mrl" and pre_metrics["stage"] == "pretrain"
    assert pre_metrics["checkpoint"] == str(best_pre.relative_to(run))
    assert pre_metrics["widths"]
    assert {w["classifier"] for w in pre_metrics["widths"].values()} == {"probe"}
    assert (tmp_path / "outputs" / "results" / "pretrain-mrl" / "metrics.json").is_file()
    with pytest.raises(ValueError, match="either"):
        evaluate(cfg, tmp_path, best_ft, pretrained=best_pre)


def test_finetuning_updates_encoder_when_not_frozen(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    cfg = _cfg(tmp_path, "baseline", freeze=0)
    best_pre = Pretrainer(cfg).fit(tmp_path)
    best_ft = Trainer(cfg).fit(tmp_path, init_from=best_pre)
    pre = torch.load(best_pre, map_location="cpu", weights_only=False)["state_dict"]
    ft = torch.load(best_ft, map_location="cpu", weights_only=False)["state_dict"]
    assert not torch.equal(pre["encoder.gru.weight_ih_l0"], ft["model.encoder.gru.weight_ih_l0"])


def test_load_pretrained_rejects_wrong_checkpoints(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    cfg = _cfg(tmp_path, "baseline", epochs=1)
    best_pre = Pretrainer(cfg).fit(tmp_path)
    best_ft = Trainer(cfg).fit(tmp_path)
    vocabulary = {
        w: i
        for i, w in enumerate(torch.load(best_pre, weights_only=False)["arxiv_mrl"]["vocabulary"])
    }

    with pytest.raises(ValueError, match="not a pre-training checkpoint"):
        load_pretrained_encoder_state(best_ft, cfg, vocabulary)
    with pytest.raises(ValueError, match="vocabulary differs"):
        load_pretrained_encoder_state(best_pre, cfg, {"<pad>": 0})
    other_model = dataclasses.replace(
        cfg, model=dataclasses.replace(cfg.model, token_embedding_dim=24)
    )
    with pytest.raises(ValueError, match="model config"):
        load_pretrained_encoder_state(best_pre, other_model, vocabulary)
    with pytest.raises(FileNotFoundError):
        load_pretrained_encoder_state(tmp_path / "nope.ckpt", cfg, vocabulary)


def test_failed_init_creates_no_finetune_run(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    cfg = _cfg(tmp_path, "baseline")
    with pytest.raises(FileNotFoundError, match="not found"):
        Trainer(cfg).fit(tmp_path, init_from=tmp_path / "nope.ckpt")
    assert not (tmp_path / "outputs").exists()
    with pytest.raises(FileNotFoundError, match="make pretrain"):
        find_latest_pretrain_checkpoint(tmp_path, cfg)


def test_pretrain_config_validation(tmp_path: Path) -> None:
    import shutil

    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    path = tmp_path / "configs" / "pretrain.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("temperature: 0.1", "temperature: 0"))
    with pytest.raises(ValueError, match="temperature"):
        load_config(tmp_path, "mrl")


def test_load_pretrained_accepts_checkpoint_saved_before_transformer_fields(
    tmp_path: Path,
) -> None:
    _write_cache(tmp_path)
    cfg = _cfg(tmp_path)
    best_pre = Pretrainer(cfg).fit(tmp_path)
    ckpt = torch.load(best_pre, map_location="cpu", weights_only=False)
    vocabulary = ckpt["arxiv_mrl"]["vocabulary"]
    for key in ("num_heads", "ffn_multiplier", "rope_theta"):
        del ckpt["arxiv_mrl"]["config"]["model"][key]
    legacy = tmp_path / "legacy.ckpt"
    torch.save(ckpt, legacy)
    state = load_pretrained_encoder_state(legacy, cfg, dict(vocabulary))
    assert any(name.startswith("gru.") for name in state)


def test_pretrain_then_finetune_with_transformer_encoder(tmp_path: Path) -> None:
    _write_cache(tmp_path)
    base = _cfg(tmp_path)
    tcfg = load_config(REPO_ROOT, "mrl", model="model_transformer")
    cfg = dataclasses.replace(
        base,
        model=dataclasses.replace(tcfg.model, hidden_dim=32, token_embedding_dim=16, num_layers=2),
    )
    best_pre = Pretrainer(cfg).fit(tmp_path)
    best_ft = Trainer(cfg).fit(tmp_path, init_from=best_pre)
    assert best_pre.is_file() and best_ft.is_file()
    state = load_pretrained_encoder_state(
        best_pre,
        cfg,
        {
            w: i
            for i, w in enumerate(
                torch.load(best_pre, weights_only=False)["arxiv_mrl"]["vocabulary"]
            )
        },
    )
    assert any(name.startswith("blocks.") for name in state)
