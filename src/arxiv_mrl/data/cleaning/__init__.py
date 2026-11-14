"""Data-cleaning module with cleaning funnel report.

Each public function is either:
  - A *filter* returning ``(keep: bool, reason: str)`` (keep=False means drop).
  - A *transformer* returning the cleaned text string.

Submodules:
* :mod:`.constants` — shared regex / lookup-table constants.
* :mod:`.config` — ``CleaningConfig`` + YAML loading helper.
* :mod:`.transformers` — pure text transformer functions.
* :mod:`.filters` — pure filter functions.
* :mod:`.cleaner` — ``Cleaner`` orchestrator + funnel report.
"""

from __future__ import annotations

from arxiv_mrl.data.cleaning.cleaner import Cleaner
from arxiv_mrl.data.cleaning.config import CleaningConfig, load_cleaning_config
from arxiv_mrl.data.cleaning.filters import (
    filter_abstract_length,
    filter_empty_title,
    filter_english,
    filter_withdrawn,
)
from arxiv_mrl.data.cleaning.transformers import (
    handle_latex,
    normalize_unicode,
    replace_entities,
    unescape_html,
)

__all__ = [
    "Cleaner",
    "CleaningConfig",
    "filter_abstract_length",
    "filter_empty_title",
    "filter_english",
    "filter_withdrawn",
    "handle_latex",
    "load_cleaning_config",
    "normalize_unicode",
    "replace_entities",
    "unescape_html",
]
