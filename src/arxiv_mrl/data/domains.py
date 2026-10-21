"""arXiv OAI-PMH domain (setSpec) registry.

Each entry maps a short domain key used on the CLI / Airflow UI to the
OAI-PMH ``set`` parameter understood by https://oaipmh.arxiv.org/oai.

Group-level sets (e.g. ``cs``, ``math``) harvest the full domain.
Archive/category-level sets (e.g. ``cs:cs:LG``) are more granular.

The complete list of valid sets can be retrieved with::

    GET https://oaipmh.arxiv.org/oai?verb=ListSets
"""

from __future__ import annotations


DOMAINS: dict[str, str] = {
    # -- Broad group-level sets -------------------------------------------
    "cs":           "cs",
    "math":         "math",
    "physics":      "physics",
    "astro-ph":     "physics:astro-ph",
    "cond-mat":     "physics:cond-mat",
    "hep":          "physics:hep",
    "hep-ex":       "physics:hep-ex",
    "hep-lat":      "physics:hep-lat",
    "hep-ph":       "physics:hep-ph",
    "hep-th":       "physics:hep-th",
    "quant-ph":     "physics:quant-ph",
    "gr-qc":        "physics:gr-qc",
    "nucl":         "physics:nucl",
    "stat":         "stat",
    "eess":         "eess",
    "econ":         "econ",
    "q-bio":        "q-bio",
    "q-fin":        "q-fin",

    # -- Specific CS categories -------------------------------------------
    "cs.AI":        "cs:cs:AI",
    "cs.CL":        "cs:cs:CL",
    "cs.CV":        "cs:cs:CV",
    "cs.DS":        "cs:cs:DS",
    "cs.IR":        "cs:cs:IR",
    "cs.LG":        "cs:cs:LG",
    "cs.NE":        "cs:cs:NE",
    "cs.RO":        "cs:cs:RO",

    # -- Specific math categories -----------------------------------------
    "math.AG":      "math:math:AG",
    "math.CO":      "math:math:CO",
    "math.PR":      "math:math:PR",
    "math.ST":      "math:math:ST",

    # -- Statistics categories --------------------------------------------
    "stat.ML":      "stat:stat:ML",
}

AVAILABLE_DOMAINS: list[str] = sorted(DOMAINS)


def resolve_set(domain: str) -> str:
    """Return the OAI-PMH ``set`` value for *domain*.

    Args:
        domain: A key from :data:`DOMAINS` **or** a raw OAI-PMH setSpec
                (passed through unchanged so power users can specify
                arbitrary sets without editing this file).

    Returns:
        The OAI-PMH setSpec string.

    Raises:
        ValueError: If *domain* is not a known key and looks malformed.
    """
    if domain in DOMAINS:
        return DOMAINS[domain]
    import re
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9:.\-]*", domain):
        return domain
    raise ValueError(
        f"Unknown domain {domain!r}. "
        f"Available domains: {', '.join(AVAILABLE_DOMAINS)}"
    )
