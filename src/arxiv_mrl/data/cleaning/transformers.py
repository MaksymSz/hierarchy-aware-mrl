"""Pure text transformer functions (return the cleaned text string)."""

from __future__ import annotations

import html
import re
import unicodedata

from arxiv_mrl.data.cleaning.constants import (
    _ARXIV_ID_RE,
    _BRACKET_MATH_RE,
    _CONTROL_RE,
    _DISPLAY_MATH_RE,
    _DOI_RE,
    _EMAIL_RE,
    _GREEK_MAP,
    _INLINE_MATH_RE,
    _LATEX_BRACE_RE,
    _LATEX_COMMAND_RE,
    _LATEX_TEXT_COMMAND_RE,
    _NUMBER_RE,
    _PAREN_MATH_RE,
    _SYMBOLIC_COMMAND_RE,
    _URL_RE,
)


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
