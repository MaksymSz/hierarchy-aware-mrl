"""Data-cleaning module with cleaning funnel report.

Each public function is either:
  - A *filter* returning ``(keep: bool, reason: str)`` (keep=False means drop).
  - A *transformer* returning the cleaned text string.

"""

from __future__ import annotations

import html
import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Regex constants

# Inline math: $...$ (non-greedy, no newline inside) and $$...$$
_DISPLAY_MATH_RE = re.compile(r"\$\$.*?\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"\$[^\$\n]+?\$")

# \(...\) and \[...\] display math
_PAREN_MATH_RE = re.compile(r"\\\(.*?\\\)", re.DOTALL)
_BRACKET_MATH_RE = re.compile(r"\\\[.*?\\\]", re.DOTALL)

# LaTeX commands with meaningful text: \emph{x}, \textbf{x}, \text{x}, etc.
_LATEX_TEXT_COMMAND_RE = re.compile(
    r"\\(?:emph|textbf|textit|texttt|text|mathrm|mathbf|mathit|operatorname)\{([^{}]*?)\}"
)

# Simple single-letter Greek / other symbolic commands that map to text
_GREEK_MAP: dict[str, str] = {
    "alpha": "alpha",
    "beta": "beta",
    "gamma": "gamma",
    "delta": "delta",
    "epsilon": "epsilon",
    "zeta": "zeta",
    "eta": "eta",
    "theta": "theta",
    "iota": "iota",
    "kappa": "kappa",
    "lambda": "lambda",
    "mu": "mu",
    "nu": "nu",
    "xi": "xi",
    "pi": "pi",
    "rho": "rho",
    "sigma": "sigma",
    "tau": "tau",
    "upsilon": "upsilon",
    "phi": "phi",
    "chi": "chi",
    "psi": "psi",
    "omega": "omega",
    "Alpha": "Alpha",
    "Beta": "Beta",
    "Gamma": "Gamma",
    "Delta": "Delta",
    "Epsilon": "Epsilon",
    "Lambda": "Lambda",
    "Sigma": "Sigma",
    "Omega": "Omega",
    "infty": "infinity",
    "leq": "<=",
    "geq": ">=",
    "neq": "!=",
    "approx": "approximately",
    "propto": "proportional to",
    "in": "in",
    "notin": "not in",
    "subset": "subset",
    "cup": "union",
    "cap": "intersection",
    "forall": "for all",
    "exists": "there exists",
    "rightarrow": "->",
    "leftarrow": "<-",
    "Rightarrow": "=>",
    "Leftarrow": "<=",
    "leftrightarrow": "<->",
    "cdot": ".",
    "times": "x",
    "div": "/",
    "pm": "+-",
    "nabla": "nabla",
    "partial": "partial",
    "sum": "sum",
    "prod": "prod",
    "int": "integral",
}
_SYMBOLIC_COMMAND_RE = re.compile(r"\\([A-Za-z]+)")

# Remaining LaTeX commands (remove them)
_LATEX_COMMAND_RE = re.compile(r"\\[A-Za-z]+\*?\s*(?:\{[^{}]*\}|\[[^\[\]]*\])*")
_LATEX_BRACE_RE = re.compile(r"[{}]")

# Entity replacement patterns
_URL_RE = re.compile(
    r"https?://[^\s<>\"',;)]+|www\.[^\s<>\"',;)]+", re.IGNORECASE
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_ARXIV_ID_RE = re.compile(
    r"\b(?:arXiv:|arxiv:)?(?:\d{4}\.\d{4,5}(?:v\d+)?|"
    r"[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)\b",
    re.IGNORECASE,
)
_DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s\"',;)]+")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*(?:[eE][+-]?\d+)?\b")

# Control characters (keep newlines and tabs for now; they're collapsed later)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Withdrawn abstract heuristics
_WITHDRAWN_PATTERNS = [
    re.compile(r"this\s+(?:paper|article|preprint)\s+has\s+been\s+withdrawn", re.IGNORECASE),
    re.compile(r"withdrawn\s+by\s+(?:the\s+)?(?:author|authors)", re.IGNORECASE),
    re.compile(r"paper\s+withdrawn", re.IGNORECASE),
    re.compile(r"this\s+submission\s+has\s+been\s+withdrawn", re.IGNORECASE),
]

# English detection: simple stop-word ratio heuristic (no heavy deps)
_EN_STOPWORDS = frozenset(
    "the a an and or but is are was were be been being have has had do does did "
    "will would could should may might shall can cannot i we you he she they it "
    "this that these those with from for of in on at by to into as not no more "
    "about up out if so then than when where which who whom what how all any both "
    "each few more most other some such only own same than too very just because "
    "while after before since until although though even still also between through".split()
)

# Dataclasses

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


# Pure transformer functions

def unescape_html(text: str) -> str:
    """Unescape HTML entities: ``&amp;`` → ``&``, ``&lt;`` → ``<``, etc."""
    return html.unescape(text)


def normalize_unicode(text: str) -> str:
    """NFKC normalisation + control-character removal + whitespace collapse."""
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def handle_latex(text: str, mode: str = "placeholder") -> str:
    """Handle LaTeX math and commands.

    Args:
        text: Input text.
        mode: One of ``placeholder``, ``strip``, or ``keep``.
            * ``placeholder``: replace math blocks with ``<math>``, expand known
              symbolic commands (Greek letters, etc.) to their names, strip the
              rest.
            * ``strip``: remove all LaTeX; no placeholders.
            * ``keep``: return text unchanged.
    """
    if mode == "keep":
        return text

    if mode in ("placeholder", "strip"):
        replacement = "<math>" if mode == "placeholder" else " "
        text = _DISPLAY_MATH_RE.sub(replacement, text)
        text = _BRACKET_MATH_RE.sub(replacement, text)
        text = _INLINE_MATH_RE.sub(replacement, text)
        text = _PAREN_MATH_RE.sub(replacement, text)

        if mode == "placeholder":
            text = _LATEX_TEXT_COMMAND_RE.sub(r"\1", text)
            def _expand_sym(m: re.Match[str]) -> str:
                cmd = m.group(1)
                return _GREEK_MAP.get(cmd, "")

            text = _SYMBOLIC_COMMAND_RE.sub(_expand_sym, text)
        else:
            text = _LATEX_COMMAND_RE.sub(" ", text)

        text = _LATEX_BRACE_RE.sub(" ", text)

    return re.sub(r"\s+", " ", text).strip()


def replace_entities(
    text: str,
    replace_cfg: dict[str, str],
    *,
    replace_numbers: bool = False,
) -> str:
    """Replace URLs, e-mails, arXiv IDs, DOIs, and optionally numbers.

    The replacement tokens come from ``replace_cfg`` (values from config).
    """
    url_ph = replace_cfg.get("url", "<url>")
    email_ph = replace_cfg.get("email", "<email>")
    arxiv_ph = replace_cfg.get("arxiv_id", "<arxiv>")
    doi_ph = replace_cfg.get("doi", "<doi>")
    num_ph = replace_cfg.get("number", "<num>")

    text = _URL_RE.sub(url_ph, text)
    text = _EMAIL_RE.sub(email_ph, text)
    text = _DOI_RE.sub(doi_ph, text)
    text = _ARXIV_ID_RE.sub(arxiv_ph, text)
    if replace_numbers:
        text = _NUMBER_RE.sub(num_ph, text)

    return text


# Pure filter functions — return (keep, reason)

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


# Cleaner orchestrator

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


    # Public API

    def run(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Apply all cleaning rules in sequence and return cleaned records."""
        self._funnel = []
        self._n_in = len(records)
        cfg = self.config

        # 1. HTML entity unescape (title + abstract)
        for fld in ("title", "abstract"):
            records = self._apply_transformer(
                records, fld, unescape_html, f"unescape_html_{fld}"
            )

        # 2. Unicode normalization
        for fld in ("title", "abstract"):
            records = self._apply_transformer(
                records, fld, normalize_unicode, f"normalize_unicode_{fld}"
            )

        # 3. LaTeX handling
        if cfg.latex != "keep":
            for fld in ("title", "abstract"):
                records = self._apply_transformer(
                    records, fld, handle_latex, f"handle_latex_{fld}",
                    mode=cfg.latex
                )

        # 4. Entity replacement (URLs, e-mails, arXiv IDs, DOIs; no numbers yet)
        for fld in ("title", "abstract"):
            records = self._apply_transformer(
                records, fld, replace_entities, f"replace_entities_{fld}",
                replace_cfg=cfg.replace, replace_numbers=False
            )

        # Filters
        # 5. Empty title
        records = self._apply_filter(records, filter_empty_title, "empty_title")

        # 6. Withdrawn papers
        if cfg.drop_withdrawn:
            records = self._apply_filter(records, filter_withdrawn, "withdrawn")

        # 7. Abstract length
        records = self._apply_filter(
            records,
            filter_abstract_length,
            "abstract_length",
            min_tokens=cfg.min_abstract_tokens,
            max_tokens=cfg.max_abstract_tokens,
        )

        # 8. English filter
        if cfg.english_only:
            records = self._apply_filter(
                records,
                filter_english,
                "non_english",
                threshold=cfg.english_stopword_threshold,
            )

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


# Config loading helper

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
