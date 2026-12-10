"""``CleaningConfig`` dataclass + YAML loading helper."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CleaningConfig:
    """Mirrors the ``cleaning:`` block in ``preprocessing.yaml``."""

    min_abstract_tokens: int = 20
    max_abstract_tokens: int = 600
    drop_withdrawn: bool = True
    english_only: bool = True
    english_stopword_threshold: float = 0.15
    latex: str = "placeholder"
    replace: dict[str, str] = field(
        default_factory=lambda: {
            "url": "<url>",
            "email": "<email>",
            "arxiv_id": "<arxiv>",
            "doi": "<doi>",
            "number": "<num>",
        }
    )

    def __post_init__(self) -> None:
        if self.latex not in ("placeholder", "strip", "keep"):
            raise ValueError(f"Unknown latex mode: {self.latex!r}")
        if not (0.0 <= self.english_stopword_threshold <= 1.0):
            raise ValueError("english_stopword_threshold must be in [0, 1]")
        if self.min_abstract_tokens < 1:
            raise ValueError("min_abstract_tokens must be >= 1")
        if self.max_abstract_tokens < self.min_abstract_tokens:
            raise ValueError("max_abstract_tokens must be >= min_abstract_tokens")


def load_cleaning_config(raw: dict[str, Any]) -> CleaningConfig:
    """Build a :class:`CleaningConfig` from a ``cleaning:`` YAML block."""
    replace_raw = raw.get("replace", {})
    replace: dict[str, str] = {
        k: str(v) for k, v in replace_raw.items()
    }
    return CleaningConfig(
        min_abstract_tokens=int(raw.get("min_abstract_tokens", 20)),
        max_abstract_tokens=int(raw.get("max_abstract_tokens", 600)),
        drop_withdrawn=bool(raw.get("drop_withdrawn", True)),
        english_only=bool(raw.get("english_only", True)),
        english_stopword_threshold=float(raw.get("english_stopword_threshold", 0.15)),
        latex=str(raw.get("latex", "placeholder")),
        replace=replace,
    )
