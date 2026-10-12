"""Future checkpoint evaluation producing common, comparable result artifacts."""

from pathlib import Path

from arxiv_mrl.utils.config import ProjectConfig


def evaluate(config: ProjectConfig, root: Path, checkpoint: Path | None = None) -> Path:
    """Evaluate a real checkpoint and return results/metrics.json; never use random scores."""
    raise NotImplementedError("Checkpoint evaluation is not implemented")
