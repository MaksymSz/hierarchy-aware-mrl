"""``Cleaner`` orchestrator: applies all cleaning rules and tracks a funnel report."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from arxiv_mrl.data.cleaning.config import CleaningConfig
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

logger = logging.getLogger(__name__)


@dataclass
class _FunnelStep:
    name: str
    removed: int = 0
    examples_before: list[str] = field(default_factory=list)
    examples_after: list[str] = field(default_factory=list)


class Cleaner:
    """Apply all cleaning rules and accumulate a cleaning-funnel report.

    Usage::

        cleaner = Cleaner(config)
        cleaned = cleaner.run(records)
        cleaner.save_report(artifact_dir / "cleaning_report.json")
    """

    MAX_EXAMPLES = 5

    def __init__(self, config: CleaningConfig) -> None:
        self.config = config
        self._funnel: list[_FunnelStep] = []
        self._n_in: int = 0

    def _add_step(self, name: str) -> _FunnelStep:
        step = _FunnelStep(name=name)
        self._funnel.append(step)
        return step

    def _apply_filter(
        self,
        records: list[dict[str, Any]],
        fn: Any,
        step_name: str,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Apply a filter function and record funnel statistics."""
        step = self._add_step(step_name)
        kept: list[dict[str, Any]] = []
        for r in records:
            keep, _reason = fn(r, **kwargs)
            if keep:
                kept.append(r)
            else:
                step.removed += 1
                if len(step.examples_before) < self.MAX_EXAMPLES:
                    step.examples_before.append(
                        str(r.get("abstract", ""))[:200]
                    )
        return kept

    def _apply_transformer(
        self,
        records: list[dict[str, Any]],
        field: str,
        fn: Any,
        step_name: str,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Apply a text transformer and record before/after examples."""
        step = self._add_step(step_name)
        result: list[dict[str, Any]] = []
        for r in records:
            original = str(r.get(field, ""))
            transformed = fn(original, **kwargs)
            updated = dict(r)
            updated[field] = transformed
            result.append(updated)
            if len(step.examples_before) < self.MAX_EXAMPLES and original != transformed:
                step.examples_before.append(original[:200])
                step.examples_after.append(transformed[:200])
        return result


    def _transform_fields(
        self,
        records: list[dict[str, Any]],
        fn: Any,
        prefix: str,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Apply a text transformer to both ``title`` and ``abstract``."""
        for fld in ("title", "abstract"):
            records = self._apply_transformer(records, fld, fn, f"{prefix}_{fld}", **kwargs)
        return records

    def clean_html_unescape(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Unescape HTML entities in titles and abstracts."""
        return self._transform_fields(records, unescape_html, "unescape_html")

    def clean_unicode(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Normalize Unicode characters in titles and abstracts."""
        return self._transform_fields(records, normalize_unicode, "normalize_unicode")

    def clean_latex(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Normalize or strip LaTeX markup according to ``config.latex``."""
        if self.config.latex == "keep":
            return records
        return self._transform_fields(
            records, handle_latex, "handle_latex", mode=self.config.latex
        )

    def clean_entities(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Replace URLs, e-mails, arXiv IDs, and DOIs (excluding standalone numbers)."""
        return self._transform_fields(
            records,
            replace_entities,
            "replace_entities",
            replace_cfg=self.config.replace,
            replace_numbers=False,
        )

    def filter_empty_titles(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Drop records with an empty title."""
        return self._apply_filter(records, filter_empty_title, "empty_title")

    def filter_withdrawn_papers(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Drop withdrawn papers when ``config.drop_withdrawn`` is enabled."""
        if not self.config.drop_withdrawn:
            return records
        return self._apply_filter(records, filter_withdrawn, "withdrawn")

    def filter_by_abstract_length(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Drop records whose abstract length falls outside configured token bounds."""
        return self._apply_filter(
            records,
            filter_abstract_length,
            "abstract_length",
            min_tokens=self.config.min_abstract_tokens,
            max_tokens=self.config.max_abstract_tokens,
        )

    def filter_non_english(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Drop non-English records when ``config.english_only`` is enabled."""
        if not self.config.english_only:
            return records

        return self._apply_filter(
            records,
            filter_english,
            "non_english",
            threshold=self.config.english_stopword_threshold,
        )

    def run(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Apply all cleaning rules in sequence and return cleaned records."""
        self._funnel = []
        self._n_in = len(records)

        records = self.clean_html_unescape(records)
        records = self.clean_unicode(records)
        records = self.clean_latex(records)
        records = self.clean_entities(records)
        records = self.filter_empty_titles(records)
        records = self.filter_withdrawn_papers(records)
        records = self.filter_by_abstract_length(records)
        records = self.filter_non_english(records)

        n_out = len(records)
        total_removed = self._n_in - n_out
        logger.info(
            "Cleaning funnel: %d → %d records (removed %d / %.1f%%)",
            self._n_in,
            n_out,
            total_removed,
            100.0 * total_removed / max(self._n_in, 1),
        )
        return records

    def report(self) -> dict[str, Any]:
        """Return the cleaning funnel as a JSON-serialisable dict."""
        steps = []
        for s in self._funnel:
            steps.append(
                {
                    "step": s.name,
                    "removed": s.removed,
                    "examples_before": s.examples_before,
                    "examples_after": s.examples_after,
                }
            )
        total_removed = sum(s.removed for s in self._funnel)
        return {
            "n_in": self._n_in,
            "n_out": self._n_in - total_removed,
            "total_removed": total_removed,
            "removal_rate": total_removed / max(self._n_in, 1),
            "steps": steps,
        }

    def save_report(self, path: Path) -> None:
        """Write :meth:`report` to *path* as pretty-printed JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(self.report(), fh, indent=2, ensure_ascii=False)
        logger.info("Cleaning report saved to %s", path)
