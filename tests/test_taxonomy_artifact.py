import json
from pathlib import Path

import pytest

from arxiv_mrl.data.taxonomy import Taxonomy


def test_taxonomy_json_requires_provenance_and_loads_paths(tmp_path: Path) -> None:
    artifact = tmp_path / "taxonomy.json"
    data = {
        "source": "test fixture",
        "version": "v1",
        "nodes": [
            {"id": "g:cs", "level": "group", "parent": None},
            {"id": "cs.LG", "level": "category", "parent": "g:cs"},
        ],
    }
    artifact.write_text(json.dumps(data))
    assert Taxonomy.from_json(artifact).path("cs.LG") == ("g:cs", "cs.LG")
    del data["version"]
    artifact.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="provenance"):
        Taxonomy.from_json(artifact)


def test_committed_taxonomy_artifact() -> None:
    taxonomy_path = Path(__file__).resolve().parents[1] / "data" / "interim" / "taxonomy.json"
    assert taxonomy_path.exists(), "data/interim/taxonomy.json must exist"

    raw = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    assert "source" in raw and raw["source"] == "https://arxiv.org/category_taxonomy"
    assert "version" in raw
    assert "aliases" in raw and isinstance(raw["aliases"], list)
    assert "retired" in raw and isinstance(raw["retired"], list)

    tax = Taxonomy.from_json(taxonomy_path)

    spot_checked = [
        ("cs.AI", ("g:cs", "cs.AI")),
        ("cs.LG", ("g:cs", "cs.LG")),
        ("cs.CV", ("g:cs", "cs.CV")),
        ("cs.CL", ("g:cs", "cs.CL")),
        ("cs.CR", ("g:cs", "cs.CR")),
        ("math.PR", ("g:math", "math.PR")),
        ("math.ST", ("g:math", "math.ST")),
        ("math.AG", ("g:math", "math.AG")),
        ("astro-ph.CO", ("g:physics", "a:astro-ph", "astro-ph.CO")),
        ("astro-ph.EP", ("g:physics", "a:astro-ph", "astro-ph.EP")),
        ("cond-mat.mes-hall", ("g:physics", "a:cond-mat", "cond-mat.mes-hall")),
        ("gr-qc", ("g:physics", "gr-qc")),
        ("hep-th", ("g:physics", "hep-th")),
        ("math-ph", ("g:physics", "math-ph")),
        ("quant-ph", ("g:physics", "quant-ph")),
        ("stat.ML", ("g:stat", "stat.ML")),
        ("stat.AP", ("g:stat", "stat.AP")),
        ("q-bio.BM", ("g:q-bio", "q-bio.BM")),
        ("q-fin.ST", ("g:q-fin", "q-fin.ST")),
        ("econ.EM", ("g:econ", "econ.EM")),
    ]
    for cat_id, expected_path in spot_checked:
        assert tax.path(cat_id) == expected_path

    for alias in raw["aliases"]:
        with pytest.raises(KeyError):
            tax.path(alias["from"])


def test_with_synthetic_other_adds_sibling_buckets_without_touching_original() -> None:
    from arxiv_mrl.data.taxonomy import Taxonomy, TaxonomyNode

    base = Taxonomy(
        [
            TaxonomyNode("g:physics", "group", None),
            TaxonomyNode("a:astro-ph", "archive", "g:physics"),
            TaxonomyNode("astro-ph.CO", "category", "a:astro-ph"),
            TaxonomyNode("g:cs", "group", None),
            TaxonomyNode("cs.AI", "category", "g:cs"),
            TaxonomyNode("quant-ph", "category", "g:physics"),
        ]
    )
    extended = base.with_synthetic_other()

    assert extended.path("astro-ph.other") == ("g:physics", "a:astro-ph", "astro-ph.other")
    assert extended.path("cs.other") == ("g:cs", "cs.other")
    assert "quant-ph.other" not in extended.categories  # no dotted parent: nothing to merge into
    assert "astro-ph.other" not in base.categories
    assert extended.with_synthetic_other().categories == extended.categories
