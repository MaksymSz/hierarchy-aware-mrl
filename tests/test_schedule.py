"""Learning-rate schedule and embedding-init options (opt-in; defaults keep old behaviour)."""

import dataclasses
import math
from pathlib import Path

import pytest
import torch

from arxiv_mrl.models.encoder import BiGRUAttentionEncoder
from arxiv_mrl.training.schedule import lr_multiplier
from arxiv_mrl.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_constant_schedule_is_identity() -> None:
    assert all(lr_multiplier(s, 100, 0.0, "constant") == 1.0 for s in range(100))


def test_warmup_ramps_linearly_then_holds_for_constant() -> None:
    values = [lr_multiplier(s, 100, 0.1, "constant") for s in range(100)]
    assert values[0] == pytest.approx(0.1) and values[9] == pytest.approx(1.0)
    assert all(v == 1.0 for v in values[10:])


def test_cosine_decays_from_one_to_zero_after_warmup() -> None:
    total, ratio = 200, 0.05
    warmup = int(total * ratio)
    assert lr_multiplier(warmup, total, ratio, "cosine") == pytest.approx(1.0)
    mid = warmup + (total - warmup) // 2
    assert lr_multiplier(mid, total, ratio, "cosine") == pytest.approx(0.5, abs=0.02)
    assert lr_multiplier(total - 1, total, ratio, "cosine") < 0.01
    values = [lr_multiplier(s, total, ratio, "cosine") for s in range(warmup, total)]
    assert all(a >= b for a, b in zip(values, values[1:], strict=False))
    assert all(0.0 <= v <= 1.0 for v in values) and not any(math.isnan(v) for v in values)


def test_unknown_schedule_rejected() -> None:
    with pytest.raises(ValueError, match="schedule"):
        lr_multiplier(0, 10, 0.0, "linear")


def test_embedding_init_std_default_is_unchanged_and_override_applies() -> None:
    cfg = load_config(ROOT, "baseline")
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, token_embedding_dim=64))
    default = BiGRUAttentionEncoder(cfg.model, 2000).embedding.weight
    assert default[2:].std().item() == pytest.approx(1.0, abs=0.05)
    small = dataclasses.replace(cfg.model, embedding_init_std=0.1)
    weight = BiGRUAttentionEncoder(small, 2000).embedding.weight
    assert weight[2:].std().item() == pytest.approx(0.1, abs=0.01)
    assert torch.count_nonzero(weight[0]) == 0  # padding row stays zero


def test_default_embedding_init_matches_legacy_rng_stream() -> None:
    cfg = load_config(ROOT, "baseline")
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, token_embedding_dim=16))
    torch.manual_seed(0)
    new = BiGRUAttentionEncoder(cfg.model, 50).embedding.weight.detach().clone()
    torch.manual_seed(0)
    legacy = torch.nn.Embedding(50, 16, padding_idx=0).weight.detach()
    torch.testing.assert_close(new, legacy)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("model", "embedding_init_std", 0),
        ("training", "lr_schedule", "linear"),
        ("training", "warmup_ratio", 1.0),
        ("training", "warmup_ratio", -0.1),
    ],
)
def test_bad_options_rejected(section: str, key: str, value: object, tmp_path: Path) -> None:
    import shutil

    import yaml

    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    path = tmp_path / "configs" / f"{section}.yaml"
    content = yaml.safe_load(path.read_text())
    content[key] = value
    path.write_text(yaml.safe_dump(content))
    with pytest.raises(ValueError):
        load_config(tmp_path, "baseline")
