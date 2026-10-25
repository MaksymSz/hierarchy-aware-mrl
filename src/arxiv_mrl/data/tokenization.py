"""Rule-based tokenizer for arXiv abstracts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Regex pre-compilation — done once at module import

# Atomic placeholder tokens (never split)
_PLACEHOLDER_RE = re.compile(r"<(?:math|url|email|arxiv|doi|num)>")

# Token consisting entirely of digits with internal punctuation (., , : ;)
# e.g. 3.14  1,000  12:30  2.5e-3 (captured before generic punct splitting)
_NUMERIC_INTERNAL_PUNCT_RE = re.compile(
    r"\d[\d.,:/]*\d(?:[eE][+-]?\d+)?"  # at least two digits with internal punct + optional exponent
    r"|"
    r"\d+[eE][+-]?\d+"  # simple scientific notation: 2e-3, 5E10
)

# Numeric range: digit+ - digit+ (for split_numeric_ranges)
_NUMERIC_RANGE_RE = re.compile(r"(\d+)-(\d+)")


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
    hyphens: str = "keep_compounds"  # keep_compounds | split | split_numeric_ranges

    def __post_init__(self) -> None:
        if self.hyphens not in ("keep_compounds", "split", "split_numeric_ranges"):
            raise ValueError(f"Unknown hyphens policy: {self.hyphens!r}")


class Tokenizer:
    """Rule-based tokenizer.

    Usage::

        cfg = TokenizerConfig()
        tok = Tokenizer(cfg)
        tokens = tok.tokenize("The model achieves state-of-the-art results, e.g. 3.14.")
    """

    def __init__(self, config: TokenizerConfig | None = None) -> None:
        self.config = config or TokenizerConfig()
        # Build abbreviation set and compile a regex for quick matching
        # We need longest-match first so sort by length descending
        sorted_abbrevs = sorted(self.config.abbreviations, key=len, reverse=True)
        # Escape each abbreviation for regex
        escaped = [re.escape(a) for a in sorted_abbrevs]
        if escaped:
            self._abbrev_re = re.compile(
                r"(?<!\w)(?:" + "|".join(escaped) + r")(?!\w)",
                re.IGNORECASE,
            )
        else:
            self._abbrev_re = re.compile(r"(?!x)x")  # never matches

    # Public API

    def tokenize(self, text: str) -> list[str]:
        """Tokenize *text* according to the configured rules.

        Returns a list of string tokens.
        """
        if not text:
            return []

        protected: list[tuple[int, int, str]] = []  # (start, end, token)

        # --- Step 1: protect placeholders ---
        for m in _PLACEHOLDER_RE.finditer(text):
            protected.append((m.start(), m.end(), m.group()))

        # --- Step 2: protect abbreviations ---
        for m in self._abbrev_re.finditer(text):
            protected.append((m.start(), m.end(), m.group()))

        # --- Step 3: protect numeric tokens with internal punctuation ---
        if self.config.keep_numeric_punct:
            for m in _NUMERIC_INTERNAL_PUNCT_RE.finditer(text):
                protected.append((m.start(), m.end(), m.group()))

        # Sort protected spans by start, resolve overlaps (keep longest / first)
        protected = _remove_overlaps(sorted(protected, key=lambda x: (x[0], -(x[1] - x[0]))))

        # --- Step 4: split the unprotected intervals ---
        tokens: list[str] = []
        prev_end = 0
        for start, end, tok in protected:
            # Regular span before this protected region
            segment = text[prev_end:start]
            tokens.extend(self._split_regular(segment))
            tokens.append(tok)
            prev_end = end
        # Trailing segment
        tokens.extend(self._split_regular(text[prev_end:]))

        # --- Step 5: post-process apostrophes ---
        if not self.config.keep_internal_apostrophes:
            tokens = self._split_apostrophes(tokens)

        # --- Step 6: hyphen policy ---
        tokens = self._apply_hyphen_policy(tokens)

        # Filter empty strings
        return [t for t in tokens if t]

    # Private helpers

    def _split_regular(self, segment: str) -> list[str]:
        """Split a non-protected segment on whitespace and punctuation.

        Keeps tokens that are purely alphanumeric.  Punctuation characters
        that are *not* consumed by protection rules become separate tokens or
        are discarded (trailing/leading punctuation on words is stripped).
        """
        # Split on whitespace first
        raw_words = segment.split()
        result: list[str] = []
        for word in raw_words:
            # Strip leading/trailing punctuation (except apostrophes if we're
            # preserving internal ones)
            stripped = self._strip_boundary_punct(word)
            if stripped:
                result.append(stripped)
        return result

    @staticmethod
    def _strip_boundary_punct(word: str) -> str:
        """Remove leading and trailing non-alphanumeric characters, keeping
        the internal structure intact."""
        # Use regex: strip leading and trailing punctuation/symbols
        return re.sub(r"^[^\w<>]+|[^\w'>]+$", "", word)

    def _split_apostrophes(self, tokens: list[str]) -> list[str]:
        """Split tokens on apostrophes (if apostrophe preservation is off)."""
        result: list[str] = []
        for tok in tokens:
            if "'" in tok and not _PLACEHOLDER_RE.fullmatch(tok):
                parts = tok.split("'")
                result.extend(p for p in parts if p)
            else:
                result.append(tok)
        return result

    def _apply_hyphen_policy(self, tokens: list[str]) -> list[str]:
        """Apply the hyphen splitting policy."""
        policy = self.config.hyphens
        if policy == "keep_compounds":
            return tokens  # hyphens stay

        result: list[str] = []
        for tok in tokens:
            if _PLACEHOLDER_RE.fullmatch(tok) or "-" not in tok:
                result.append(tok)
                continue

            if policy == "split":
                parts = tok.split("-")
                result.extend(p for p in parts if p)
            elif policy == "split_numeric_ranges":
                # Only split digit-hyphen-digit patterns
                m = _NUMERIC_RANGE_RE.fullmatch(tok)
                if m:
                    result.extend([m.group(1), "-", m.group(2)])
                else:
                    result.append(tok)
        return result


# Utility: overlap removal


def _remove_overlaps(spans: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Remove overlapping protected spans, keeping the first (longest-match priority)."""
    result: list[tuple[int, int, str]] = []
    last_end = -1
    for start, end, tok in spans:
        if start >= last_end:
            result.append((start, end, tok))
            last_end = end
    return result


# Config loading helper


def load_tokenizer_config(raw: dict[str, Any]) -> TokenizerConfig:
    """Build a :class:`TokenizerConfig` from the ``tokenizer:`` YAML block."""
    abbrevs = raw.get("abbreviations", [])
    return TokenizerConfig(
        keep_numeric_punct=bool(raw.get("keep_numeric_punct", True)),
        abbreviations=tuple(str(a) for a in abbrevs),
        keep_internal_apostrophes=bool(raw.get("keep_internal_apostrophes", True)),
        hyphens=str(raw.get("hyphens", "keep_compounds")),
    )


# Module-level convenience

_DEFAULT_TOKENIZER: Tokenizer | None = None


def tokenize(text: str, cfg: TokenizerConfig | None = None) -> list[str]:
    """Module-level tokenize function.

    Uses a cached default :class:`Tokenizer` when *cfg* is ``None``.
    """
    global _DEFAULT_TOKENIZER
    if cfg is None:
        if _DEFAULT_TOKENIZER is None:
            _DEFAULT_TOKENIZER = Tokenizer()
        return _DEFAULT_TOKENIZER.tokenize(text)
    return Tokenizer(cfg).tokenize(text)
