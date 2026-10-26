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
