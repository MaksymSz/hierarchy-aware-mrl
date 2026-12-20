import shutil
from pathlib import Path

import pytest
import yaml

from arxiv_mrl.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["baseline", "mrl", "hierarchical", "hierarchy_mrl"])
def test_experiment_loads(name: str) -> None:
    config = load_config(ROOT, name)
    assert config.model.embedding_dim == 512
    assert config.data.target_papers == 200_000
    assert config.training.seed == 42
    assert config.experiment.active_dimensions in ((512,), (32, 64, 128, 256, 512))


@pytest.mark.parametrize("name", ["../baseline", "", "bad/name"])
def test_unsafe_experiment_name_rejected(name: str) -> None:
    with pytest.raises(ValueError):
        load_config(ROOT, name)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("model", "embedding_dim", 31),
        ("model", "matryoshka_dimensions", [32.0, 64.0, 128.0, 256.0, 512.0]),
        ("model", "pretrained", True),
        ("training", "seed", -1),
        ("training", "seed", True),
        ("training", "learning_rate", float("nan")),
        ("data", "target_papers", 10),
        ("data", "raw_dir", "D:raw"),
        ("data", "raw_dir", "D:/raw"),
        ("data", "raw_dir", "/raw"),
        ("data", "split_ratios", [0.8, 0.2, 0.2]),
        ("model", "typo", 123),
    ],
)
def test_bad_shared_config_rejected(section: str, key: str, value: object, tmp_path: Path) -> None:
    import shutil

    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    path = tmp_path / "configs" / f"{section}.yaml"
    content = yaml.safe_load(path.read_text())
    content[key] = value
    path.write_text(yaml.safe_dump(content))
    with pytest.raises(ValueError):
        load_config(tmp_path, "baseline")


import shutil  # noqa: E402

from arxiv_mrl.utils.config import ExperimentConfig, ModelConfig, section_matches  # noqa: E402


def _transformer_root(tmp_path: Path, **overrides: object) -> Path:
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    path = tmp_path / "configs" / "model_transformer.yaml"
    content = yaml.safe_load(path.read_text())
    content.update(overrides)
    path.write_text(yaml.safe_dump(content))
    return tmp_path


def test_transformer_config_loads() -> None:
    config = load_config(ROOT, "baseline", model="model_transformer")
    assert config.model.encoder == "transformer"
    assert config.model.hidden_dim % config.model.num_heads == 0


def test_default_model_is_still_bigru() -> None:
    assert load_config(ROOT, "baseline").model.encoder == "bigru_attention"


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_heads": 3},
        {"num_heads": 256},
        {"hidden_dim": 250, "num_heads": 2},
        {"ffn_multiplier": 0},
        {"rope_theta": -1.0},
        {"encoder": "lstm"},
    ],
)
def test_bad_transformer_config_rejected(overrides: dict, tmp_path: Path) -> None:
    root = _transformer_root(tmp_path, **overrides)
    with pytest.raises(ValueError):
        load_config(root, "baseline", model="model_transformer")


def test_model_section_matches_fills_defaults_for_old_checkpoints() -> None:
    current = load_config(ROOT, "baseline").to_dict()["model"]
    dropped = ("num_heads", "ffn_multiplier", "rope_theta")
    old = {k: v for k, v in current.items() if k not in dropped}
    assert section_matches(old, current, ModelConfig)
    assert not section_matches({**old, "hidden_dim": 999}, current, ModelConfig)


def test_section_matches_fills_experiment_defaults_for_old_checkpoints() -> None:
    current = load_config(ROOT, "mrl").to_dict()["experiment"]
    old = {k: v for k, v in current.items() if k != "model_config"}
    assert section_matches(old, current, ExperimentConfig)


@pytest.mark.parametrize("name", ["baseline", "mrl", "hierarchical", "hierarchy_mrl"])
def test_transformer_experiments_use_transformer_model_with_same_setup(name: str) -> None:
    base = load_config(ROOT, name)
    variant = load_config(ROOT, f"{name}_transformer")
    assert variant.model.encoder == "transformer" and base.model.encoder == "bigru_attention"
    for field in (
        "representation",
        "hierarchy_aware",
        "active_dimensions",
        "head_levels",
        "dimension_weights",
        "loss_weights",
    ):
        assert getattr(variant.experiment, field) == getattr(base.experiment, field), field


def test_model_flag_overrides_experiment_model_config() -> None:
    config = load_config(ROOT, "mrl_transformer", model="model")
    assert config.model.encoder == "bigru_attention"


def test_data_stages_load_without_experiment(tmp_path: Path) -> None:
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    shutil.rmtree(tmp_path / "configs" / "experiments")
    config = load_config(tmp_path, None)
    assert config.data.target_papers == 200_000


def test_run_id_reuses_newest_folder_and_honours_request(tmp_path: Path) -> None:
    from arxiv_mrl.utils.runs import resolve_run_id

    (tmp_path / "outputs" / "20260101T000000").mkdir(parents=True)
    (tmp_path / "outputs" / "20260102T000000").mkdir()
    (tmp_path / "outputs" / "mlruns").mkdir()
    assert resolve_run_id(tmp_path, "outputs") == "20260102T000000"
    assert resolve_run_id(tmp_path, "outputs", "mine") == "mine"
    assert resolve_run_id(tmp_path, "outputs", "new") not in {"20260101T000000", "20260102T000000"}
