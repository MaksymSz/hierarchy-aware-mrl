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
