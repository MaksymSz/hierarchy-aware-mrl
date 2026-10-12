"""Future resumable, rate-limited arXiv OAI metadata harvesting."""

from pathlib import Path

from arxiv_mrl.utils.config import DataConfig


class ArxivCollector:
    def __init__(self, config: DataConfig) -> None:
        self.config = config

    def collect(self, root: Path) -> Path:
        """Persist raw responses and source/retrieval provenance; return manifest path."""
        raise NotImplementedError("arXiv harvesting is not implemented; no network request made")
