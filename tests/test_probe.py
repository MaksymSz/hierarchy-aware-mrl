"""Linear probe: prediction, top-k ids, masking and degenerate labels."""

import pytest
import torch

from arxiv_mrl.evaluation.probe import fit_predict_probe


def _blobs() -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    centers = torch.tensor([[5.0, 0.0], [0.0, 5.0], [-5.0, -5.0]])
    y = torch.arange(3).repeat(20)
    return centers[y] + 0.1 * torch.randn(60, 2, generator=gen), y


def _probe(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor):  # noqa: ANN202
    return fit_predict_probe(x, y, mask, x, top_k=3, c=1.0, max_iter=200, seed=0)


def test_probe_separates_blobs_and_returns_top_k() -> None:
    x, y = _blobs()
    pred, top = _probe(x, y, torch.ones(60, dtype=torch.bool))
    assert (pred == y).all()
    assert top.shape == (60, 3) and (top[:, 0] == pred).all()
    assert set(top[0].tolist()) == {0, 1, 2}


def test_probe_ignores_masked_training_rows() -> None:
    x, y = _blobs()
    pred, _ = _probe(x, y, y != 2)
    assert 2 not in pred.tolist()


def test_probe_single_class_predicts_constant() -> None:
    x, y = _blobs()
    pred, top = _probe(x, y, y == 1)
    assert pred.unique().tolist() == [1] and top.shape == (60, 1)


def test_probe_requires_labeled_rows() -> None:
    x, y = _blobs()
    with pytest.raises(ValueError, match="labeled"):
        _probe(x, y, torch.zeros(60, dtype=torch.bool))
