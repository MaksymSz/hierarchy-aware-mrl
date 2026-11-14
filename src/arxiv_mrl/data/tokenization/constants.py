"""Regex constants (pre-compiled once at import) and span-overlap utility."""

from __future__ import annotations

import re

# Atomic placeholder tokens (never split)
_PLACEHOLDER_RE = re.compile(r"<(?:math|url|email|arxiv|doi|num)>")

# Token consisting entirely of digits with internal punctuation (., , : ;) e.g. 3.14  1,000  12:30  2.5e-3
_NUMERIC_INTERNAL_PUNCT_RE = re.compile(
    r"\d[\d.,:/]*\d(?:[eE][+-]?\d+)?"
    r"|"
    r"\d+[eE][+-]?\d+"
)

# Numeric range: digit+
_NUMERIC_RANGE_RE = re.compile(r"(\d+)-(\d+)")


def _remove_overlaps(spans: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Remove overlapping protected spans, keeping the first (longest-match priority)."""
    result: list[tuple[int, int, str]] = []
    last_end = -1
    for start, end, tok in spans:
        if start >= last_end:
            result.append((start, end, tok))
            last_end = end
    return result
