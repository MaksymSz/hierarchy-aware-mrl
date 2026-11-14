"""Regex and lookup-table constants shared by transformers and filters."""

from __future__ import annotations

import re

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
