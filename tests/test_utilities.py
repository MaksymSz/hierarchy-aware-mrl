import random
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import torch

from arxiv_mrl.data.dataset import PaperRecord
from arxiv_mrl.data.preprocessing import compose_text
from arxiv_mrl.data.taxonomy import Taxonomy, TaxonomyNode
from arxiv_mrl.utils.experiment import create_run
from arxiv_mrl.utils.reproducibility import seed_everything


def test_variable_depth_taxonomy_and_unknown_category() -> None:
    taxonomy = Taxonomy(
        [
            TaxonomyNode("g:physics", "group", None),
            TaxonomyNode("a:astro-ph", "archive", "g:physics"),
            TaxonomyNode("astro-ph.GA", "category", "a:astro-ph"),
            TaxonomyNode("quant-ph", "category", "g:physics"),
        ]
    )
    assert taxonomy.path("astro-ph.GA") == ("g:physics", "a:astro-ph", "astro-ph.GA")
    assert taxonomy.path("quant-ph") == ("g:physics", "quant-ph")
    with pytest.raises(KeyError):
        taxonomy.path("unknown")
    with pytest.raises(ValueError):
        taxonomy.path("g:physics")


@pytest.mark.parametrize(
    "nodes",
    [
        [TaxonomyNode("x", "category", "missing")],
        [TaxonomyNode("x", "group", "y"), TaxonomyNode("y", "archive", "x")],
        [TaxonomyNode("x", "group", None), TaxonomyNode("x", "group", None)],
        [TaxonomyNode("x", "category", None)],
    ],
)
def test_invalid_taxonomy_rejected(nodes: list[TaxonomyNode]) -> None:
    with pytest.raises(ValueError):
        Taxonomy(nodes)


def test_title_and_abstract_composition_preserves_case() -> None:
    paper = PaperRecord(
        "1234.5678", " A  Title\n", " An\nabstract ", date(2020, 1, 1), "cs.LG", ("cs.LG",)
    )
    assert compose_text(paper) == "A Title\n\nAn abstract"


def test_seed_repeats_python_and_torch_sequences() -> None:
    seed_everything(123)
    expected = (random.random(), torch.rand(3), np.random.random())
    seed_everything(123)
    assert random.random() == expected[0]
    assert torch.equal(torch.rand(3), expected[1])
    assert np.random.random() == expected[2]


def test_run_layout_snapshots_and_refuses_collision(tmp_path: Path) -> None:
    run = create_run(tmp_path, "baseline", {"seed": 42}, run_id="test-run")
    assert run == tmp_path / "baseline" / "test-run"
    assert (run / "checkpoints").is_dir()
    assert (run / "logs").is_dir()
    assert (run / "results").is_dir()
    assert "42" in (run / "config.yaml").read_text()
    with pytest.raises(FileExistsError):
        create_run(tmp_path, "baseline", {}, run_id="test-run")
    with pytest.raises(ValueError):
        create_run(tmp_path, "../unsafe", {})
