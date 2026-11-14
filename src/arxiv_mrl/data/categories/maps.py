"""Built-in alias/legacy/bare-archive category maps.

References
----------
Alias pairs verified against https://arxiv.org/category_taxonomy.
Legacy map sourced from https://info.arxiv.org/help/prep.html and the
official taxonomy at https://arxiv.org/category_taxonomy.
"""

from __future__ import annotations

# Built-in alias map  (non-canonical → canonical)
# Source: https://arxiv.org/category_taxonomy

ALIAS_MAP: dict[str, str] = {
    # Mathematics / CS aliases
    "math.IT": "cs.IT",
    "cs.NA": "math.NA",
    "cs.SY": "eess.SY",
    "eess.SY": "eess.SY",  # canonical
    "stat.TH": "math.ST",
    "math.MP": "math-ph",
    "econ.GN": "econ.GN",  # canonical
}

# Built-in legacy archive map  (old code → modern equivalent)
# Source: https://info.arxiv.org/help/prep.html

LEGACY_MAP: dict[str, str] = {
    # math sub-disciplines
    "alg-geom": "math.AG",
    "dg-ga": "math.DG",
    "funct-an": "math.FA",
    "q-alg": "math.QA",
    # nonlinear science
    "chao-dyn": "nlin.CD",
    "solv-int": "nlin.SI",
    "patt-sol": "nlin.PS",
    "adap-org": "nlin.AO",
    "comp-gas": "nlin.CG",
    # condensed matter / superconductors
    "mtrl-th": "cond-mat.mtrl-sci",
    "supr-con": "cond-mat.supr-con",
    # physics sub-disciplines
    "acc-phys": "physics.acc-ph",
    "ao-sci": "physics.ao-ph",
    "atom-ph": "physics.atom-ph",
    "chem-ph": "physics.chem-ph",
    "bayes-an": "physics.data-an",
    "plasm-ph": "physics.plasm-ph",
    # computer science / language
    "cmp-lg": "cs.CL",
}

# Un-subdivided archive prefixes (pre-split era labels)
_BARE_ARCHIVES = frozenset(
    [
        "astro-ph",
        "cond-mat",
        "gr-qc",
        "hep-ex",
        "hep-lat",
        "hep-ph",
        "hep-th",
        "math-ph",
        "nucl-ex",
        "nucl-th",
        "quant-ph",
    ]
)
