"""Pure filter functions — return ``(keep, reason)``; ``keep=False`` means drop."""

from __future__ import annotations

from typing import Any

from arxiv_mrl.data.cleaning.constants import _EN_STOPWORDS, _WITHDRAWN_PATTERNS


def filter_empty_title(record: dict[str, Any]) -> tuple[bool, str]:
    """Drop records with an empty or whitespace-only title."""
    title = str(record.get("title", "")).strip()
    if not title:
        return False, "empty_title"
    return True, ""


def filter_withdrawn(record: dict[str, Any]) -> tuple[bool, str]:
    """Drop withdrawn papers detected by heuristic patterns in the abstract."""
    abstract = str(record.get("abstract", ""))
    for pat in _WITHDRAWN_PATTERNS:
        if pat.search(abstract):
            return False, "withdrawn"
    return True, ""


def filter_abstract_length(
    record: dict[str, Any], min_tokens: int = 20, max_tokens: int = 600
) -> tuple[bool, str]:
    """Drop abstracts that are too short or too long (rough word-count)."""
    abstract = str(record.get("abstract", "")).strip()
    n = len(abstract.split())
    if n < min_tokens:
        return False, "abstract_too_short"
    if n > max_tokens:
        return False, "abstract_too_long"
    return True, ""


def filter_english(
    record: dict[str, Any], threshold: float = 0.15
) -> tuple[bool, str]:
    """Drop likely non-English records using a stop-word-ratio heuristic.

    A record is considered English if at least ``threshold`` fraction of its
    lower-cased abstract tokens appear in the English stop-word list.
    """
    abstract = str(record.get("abstract", "")).lower().split()
    if not abstract:
        return False, "non_english"
    sw_count = sum(1 for tok in abstract if tok in _EN_STOPWORDS)
    ratio = sw_count / len(abstract)
    if ratio < threshold:
        return False, "non_english"
    return True, ""
