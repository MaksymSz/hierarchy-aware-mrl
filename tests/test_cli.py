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


@pytest.mark.parametrize("stage", ["train", "evaluate"])
def test_cli_unimplemented_stage_is_failure(stage: str) -> None:
    with pytest.raises(NotImplementedError):
        main([stage, "--root", str(ROOT)])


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
