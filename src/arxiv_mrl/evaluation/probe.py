"""Linear probes: the classifier ``c`` for embeddings without trained heads."""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from torch import Tensor


def fit_predict_probe(
    train_x: Tensor,
    train_y: Tensor,
    train_mask: Tensor,
    test_x: Tensor,
    *,
    top_k: int,
    c: float,
    max_iter: int,
    seed: int,
) -> tuple[Tensor, Tensor]:
    """Softmax regression on L2-normalized vectors -> (prediction [N], top-k class ids [N, k]).

    Fitted on the labeled (``train_mask``) training rows only. With a single labeled class the
    probe predicts that class; ``k`` is then 1 and the top-k width shrinks accordingly.
    """
    if not bool(train_mask.any()):
        raise ValueError("Probe needs at least one labeled training example")
    x = F.normalize(train_x[train_mask].float(), dim=-1).numpy()
    y = train_y[train_mask].numpy()
    x_test = F.normalize(test_x.float(), dim=-1).numpy()

    classes = np.unique(y)
    if classes.size == 1:
        ids = np.repeat(classes[None, :], x_test.shape[0], axis=0)
    else:
        probe = LogisticRegression(C=c, max_iter=max_iter, random_state=seed).fit(x, y)
        order = np.argsort(-probe.predict_proba(x_test), axis=1, kind="stable")[:, :top_k]
        ids = probe.classes_[order]
    top = torch.from_numpy(ids).long()
    return top[:, 0].clone(), top
