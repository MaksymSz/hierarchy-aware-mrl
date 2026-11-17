import shutil
from pathlib import Path

import pytest

from arxiv_mrl.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_cli_validation_does_not_execute_stage(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    assert main(["train", "--root", str(tmp_path), "--validate-only"]) == 0
    assert "validated" in capsys.readouterr().out.lower()
    assert {path.name for path in tmp_path.iterdir()} == {"configs"}


def test_cli_evaluate_without_trained_run_fails(tmp_path: Path) -> None:
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    with pytest.raises(FileNotFoundError, match="No trained run"):
        main(["evaluate", "--root", str(tmp_path)])


def test_cli_train_without_processed_data_fails_before_creating_a_run(tmp_path: Path) -> None:
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    with pytest.raises(FileNotFoundError, match="make preprocess"):
        main(["train", "--root", str(tmp_path)])
    assert not (tmp_path / "outputs").exists()


def test_cli_validate_data_raw(tmp_path: Path) -> None:
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    shutil.copytree(ROOT / "data" / "interim", tmp_path / "data" / "interim")
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "tests" / "fixtures" / "mini_corpus.jsonl", raw_dir / "manifest.jsonl")
    assert main(["validate-data", "--root", str(tmp_path), "--stage", "raw"]) == 0


def test_cli_eda(tmp_path: Path) -> None:
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    proc_dir = tmp_path / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "tests" / "fixtures" / "mini_corpus.jsonl", proc_dir / "manifest.jsonl")
    assert main(["eda", "--root", str(tmp_path)]) == 0
    # Assert report generated
    reports = list((tmp_path / "outputs" / "reports").glob("*/eda/index.md"))
    assert len(reports) == 1
    assert reports[0].exists()


def test_cli_validates_transformer_model_config(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    argv = ["train", "--root", str(tmp_path), "--validate-only", "--model", "model_transformer"]
    assert main(argv) == 0
    assert "validated" in capsys.readouterr().out.lower()


def test_cli_rejects_unknown_model_config(tmp_path: Path) -> None:
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    with pytest.raises(SystemExit):
        main(["train", "--root", str(tmp_path), "--validate-only", "--model", "nope"])
