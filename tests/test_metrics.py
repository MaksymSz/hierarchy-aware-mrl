"""torchmetrics-backed classification metrics against sklearn, group collapse, consistency."""

import logging

import pytest
import torch

from arxiv_mrl.data.taxonomy import Taxonomy, TaxonomyNode
from arxiv_mrl.evaluation.metrics import (
    category_to_group_ids,
    classification_metrics,
    collapsed_group_accuracy,
    confusion_matrix,
    confusion_matrix_figure,
    hierarchical_consistency,
)

NODES = [
    TaxonomyNode("g:cs", "group", None),
    TaxonomyNode("g:physics", "group", None),
    TaxonomyNode("a:astro-ph", "archive", "g:physics"),
    TaxonomyNode("cs.LG", "category", "g:cs"),
    TaxonomyNode("cs.AI", "category", "g:cs"),
    TaxonomyNode("astro-ph.CO", "category", "a:astro-ph"),
    TaxonomyNode("gr-qc", "category", "g:physics"),
]
LABEL_MAPS = {
    "group": {"g:cs": 0, "g:physics": 1},
    "category": {"cs.LG": 0, "cs.AI": 1, "astro-ph.CO": 2, "gr-qc": 3},
}
# Class 4 exists in the universe but has no support; class 3 is predicted wrongly only.
TARGETS = torch.tensor([0, 0, 1, 1, 2, 2, 2, 3])
PREDS = torch.tensor([0, 1, 1, 1, 2, 0, 4, 2])
NUM_CLASSES = 5


@pytest.fixture
def taxonomy() -> Taxonomy:
    return Taxonomy(NODES)


def test_matches_sklearn_reference() -> None:
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    result = classification_metrics(PREDS, TARGETS, num_classes=NUM_CLASSES)
    supported = sorted(set(TARGETS.tolist()))
    y_true, y_pred = TARGETS.numpy(), PREDS.numpy()
    assert result["accuracy"] == pytest.approx(sklearn_metrics.accuracy_score(y_true, y_pred))
    assert result["micro_f1"] == pytest.approx(
        sklearn_metrics.f1_score(y_true, y_pred, average="micro")
    )
    assert result["macro_f1"] == pytest.approx(
        sklearn_metrics.f1_score(y_true, y_pred, labels=supported, average="macro")
    )
    assert result["num_supported_classes"] == len(supported)


def test_confusion_matrix_matches_sklearn() -> None:
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    matrix = confusion_matrix(PREDS, TARGETS, num_classes=NUM_CLASSES)
    expected = sklearn_metrics.confusion_matrix(
        TARGETS.numpy(), PREDS.numpy(), labels=list(range(NUM_CLASSES))
    )
    assert matrix.numpy().tolist() == expected.tolist()
    pytest.importorskip("matplotlib")
    assert confusion_matrix_figure(matrix, ["a", "b", "c", "d", "e"]) is not None


def test_zero_division_and_support_conventions_are_warned(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="arxiv_mrl.evaluation.metrics"):
        classification_metrics(PREDS, TARGETS, num_classes=NUM_CLASSES)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "predicted without support" in text and "[4]" in text
    assert "no true positives" in text and "[3]" in text


def test_no_warnings_on_perfect_predictions(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="arxiv_mrl.evaluation.metrics"):
        result = classification_metrics(TARGETS, TARGETS, num_classes=NUM_CLASSES)
    assert not caplog.records and result["macro_f1"] == pytest.approx(1.0)


def test_collapsed_group_accuracy(taxonomy: Taxonomy) -> None:
    mapping = category_to_group_ids(LABEL_MAPS, taxonomy)
    assert mapping.tolist() == [0, 0, 1, 1]
    # cs.LG<->cs.AI and astro-ph.CO<->gr-qc stay within a group; cs.LG->gr-qc crosses.
    preds = torch.tensor([1, 0, 3, 2, 0])
    targets = torch.tensor([0, 1, 2, 3, 3])
    assert collapsed_group_accuracy(preds, targets, mapping) == pytest.approx(4 / 5)


def test_category_to_group_rejects_unknown_category(taxonomy: Taxonomy) -> None:
    maps = {**LABEL_MAPS, "category": {**LABEL_MAPS["category"], "zz.ZZ": 4}}
    with pytest.raises(ValueError, match="zz.ZZ"):
        category_to_group_ids(maps, taxonomy)


def test_hierarchical_consistency_all_legal_and_mixed(taxonomy: Taxonomy) -> None:
    legal = [("g:cs", "cs.LG"), ("g:physics", "a:astro-ph", "astro-ph.CO"), ("g:physics", "gr-qc")]
    assert hierarchical_consistency(legal, taxonomy) == 1.0
    mixed = [*legal, ("g:cs", "a:astro-ph", "astro-ph.CO"), ("g:cs", "gr-qc")]
    assert hierarchical_consistency(mixed, taxonomy) == pytest.approx(3 / 5)
