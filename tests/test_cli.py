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


@pytest.mark.parametrize("stage", ["collect", "preprocess", "train", "evaluate"])
def test_cli_unimplemented_stage_is_failure(stage: str) -> None:
    with pytest.raises(NotImplementedError):
        main([stage, "--root", str(ROOT)])
