"""``TokenizerConfig`` dataclass + YAML loading helper."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TokenizerConfig:
    """Mirrors the ``tokenizer:`` block in ``preprocessing.yaml``."""

    keep_numeric_punct: bool = True
    abbreviations: tuple[str, ...] = field(
        default_factory=lambda: (
            "e.g.", "i.e.", "et al.", "etc.", "fig.", "eq.", "vs.", "resp.",
            "cf.", "approx.", "w.r.t.", "i.i.d.", "s.t.", "a.k.a.",
        )
    )
    keep_internal_apostrophes: bool = True
    hyphens: str = "keep_compounds"

    def __post_init__(self) -> None:
        if self.hyphens not in ("keep_compounds", "split", "split_numeric_ranges"):
            raise ValueError(f"Unknown hyphens policy: {self.hyphens!r}")


def load_tokenizer_config(raw: dict[str, Any]) -> TokenizerConfig:
    """Build a :class:`TokenizerConfig` from the ``tokenizer:`` YAML block."""
    abbrevs = raw.get("abbreviations", [])
    return TokenizerConfig(
        keep_numeric_punct=bool(raw.get("keep_numeric_punct", True)),
        abbreviations=tuple(str(a) for a in abbrevs),
        keep_internal_apostrophes=bool(raw.get("keep_internal_apostrophes", True)),
        hyphens=str(raw.get("hyphens", "keep_compounds")),
    )
