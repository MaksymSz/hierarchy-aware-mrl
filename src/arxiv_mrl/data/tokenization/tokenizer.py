"""Rule-based ``Tokenizer`` class."""

from __future__ import annotations

import re

from arxiv_mrl.data.tokenization.config import TokenizerConfig
from arxiv_mrl.data.tokenization.constants import (
    _NUMERIC_INTERNAL_PUNCT_RE,
    _NUMERIC_RANGE_RE,
    _PLACEHOLDER_RE,
    _remove_overlaps,
)


class Tokenizer:
    """Rule-based tokenizer.

    Usage::

        cfg = TokenizerConfig()
        tok = Tokenizer(cfg)
        tokens = tok.tokenize("The model achieves state-of-the-art results, e.g. 3.14.")
    """

    def __init__(self, config: TokenizerConfig | None = None) -> None:
        self.config = config or TokenizerConfig()
        sorted_abbrevs = sorted(self.config.abbreviations, key=len, reverse=True)
        escaped = [re.escape(a) for a in sorted_abbrevs]
        if escaped:
            self._abbrev_re = re.compile(
                r"(?<!\w)(?:" + "|".join(escaped) + r")(?!\w)",
                re.IGNORECASE,
            )
        else:
            self._abbrev_re = re.compile(r"(?!x)x")

    def tokenize(self, text: str) -> list[str]:
        """Tokenize *text* according to the configured rules.

        Returns a list of string tokens.
        """
        if not text:
            return []

        protected: list[tuple[int, int, str]] = []

        # Step 1: protect placeholders
        for m in _PLACEHOLDER_RE.finditer(text):
            protected.append((m.start(), m.end(), m.group()))

        # Step 2: protect abbreviations
        for m in self._abbrev_re.finditer(text):
            protected.append((m.start(), m.end(), m.group()))

        # Step 3: protect numeric tokens with internal punctuation
        if self.config.keep_numeric_punct:
            for m in _NUMERIC_INTERNAL_PUNCT_RE.finditer(text):
                protected.append((m.start(), m.end(), m.group()))

        protected = _remove_overlaps(sorted(protected, key=lambda x: (x[0], -(x[1] - x[0]))))

        # Step 4: split the unprotected intervals
        tokens: list[str] = []
        prev_end = 0
        for start, end, tok in protected:
            segment = text[prev_end:start]
            tokens.extend(self._split_regular(segment))
            tokens.append(tok)
            prev_end = end
        tokens.extend(self._split_regular(text[prev_end:]))

        # Step 5: post-process apostrophes
        if not self.config.keep_internal_apostrophes:
            tokens = self._split_apostrophes(tokens)

        # Step 6: hyphen policy
        tokens = self._apply_hyphen_policy(tokens)

        return [t for t in tokens if t]


    def _split_regular(self, segment: str) -> list[str]:
        """Split a non-protected segment on whitespace and punctuation.

        Keeps tokens that are purely alphanumeric.  Punctuation characters
        that are *not* consumed by protection rules become separate tokens or
        are discarded (trailing/leading punctuation on words is stripped).
        """
        raw_words = segment.split()
        result: list[str] = []
        for word in raw_words:
            stripped = self._strip_boundary_punct(word)
            if stripped:
                result.append(stripped)
        return result

    @staticmethod
    def _strip_boundary_punct(word: str) -> str:
        """Remove leading and trailing non-alphanumeric characters, keeping
        the internal structure intact."""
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
            return tokens

        result: list[str] = []
        for tok in tokens:
            if _PLACEHOLDER_RE.fullmatch(tok) or "-" not in tok:
                result.append(tok)
                continue

            if policy == "split":
                parts = tok.split("-")
                result.extend(p for p in parts if p)
            elif policy == "split_numeric_ranges":
                m = _NUMERIC_RANGE_RE.fullmatch(tok)
                if m:
                    result.extend([m.group(1), "-", m.group(2)])
                else:
                    result.append(tok)
        return result
