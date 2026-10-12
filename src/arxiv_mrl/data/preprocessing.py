"""Text composition works; deduplication, splitting and vocabulary remain scaffolded."""

from pathlib import Path

from arxiv_mrl.data.dataset import PaperRecord
from arxiv_mrl.utils.config import DataConfig


def compose_text(paper: PaperRecord) -> str:
    """Normalize whitespace independently, preserve case, then join title and abstract."""
    return f"{' '.join(paper.title.split())}\n\n{' '.join(paper.abstract.split())}"


def preprocess(config: DataConfig, root: Path) -> Path:
    """Return processed manifest after canonicalization, deduplication and splitting.

    Group all versions by canonical ID, then normalized title/abstract hash.
    Use earliest original submission for groups; assign groups chronologically
    with date-boundary ties kept together. Fit vocabulary only on training data.
    Record primary category explicitly; keep cross-lists as metadata.
    """
    raise NotImplementedError("Deduplication, chronological splitting and vocabulary not implemented")
