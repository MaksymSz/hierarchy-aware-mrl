"""Future PyTorch training loop with explicit config, manifests and artifacts."""

from pathlib import Path

from arxiv_mrl.utils.config import ProjectConfig


class Trainer:
    def __init__(self, config: ProjectConfig) -> None:
        self.config = config

    def fit(self, root: Path) -> Path:
        """Return best checkpoint path; only initialize a run after inputs validate.

        Checkpoints must include model/optimizer state, epoch, RNG states,
        resolved config, vocabulary/label maps and dataset/taxonomy provenance.
        No checkpoint or results directory is created by this skeleton.
        """
        raise NotImplementedError("PyTorch training and checkpointing are not implemented")
