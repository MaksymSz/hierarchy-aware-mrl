"""Cluster-quality metrics: k-means on L2-normalized embeddings against taxonomy labels."""

import numpy as np
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from torch import Tensor


def purity(labels: np.ndarray, clusters: np.ndarray) -> float:
    """Fraction of samples that carry the majority label of their cluster."""
    total = 0.0
    for cluster in np.unique(clusters):
        total += float(np.bincount(labels[clusters == cluster]).max())
    return total / labels.size


def clustering_metrics(
    embeddings: Tensor, labels: Tensor, *, seed: int, n_init: int = 10
) -> dict[str, float]:
    """[N,D] embeddings + [N] integer labels -> agreement of k-means with the labels.

    k equals the number of distinct labels present. Embeddings are L2-normalized, as
    the heads see them. Reports NMI (arithmetic), ARI, homogeneity, completeness,
    V-measure and purity of the k-means partition, plus the silhouette of the *true*
    labels in cosine distance (omitted unless 2 <= k < N). Needs at least 2 labels.
    """
    if embeddings.ndim != 2 or labels.ndim != 1 or embeddings.size(0) != labels.numel():
        raise ValueError("embeddings must be [N,D] and labels [N] with matching N")
    y = labels.cpu().numpy()
    k = int(np.unique(y).size)
    if k < 2:
        raise ValueError("Clustering metrics need at least 2 distinct labels")
    x = F.normalize(embeddings.float(), dim=-1).cpu().numpy()
    clusters = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(x)

    result = {
        "nmi": float(normalized_mutual_info_score(y, clusters)),
        "ari": float(adjusted_rand_score(y, clusters)),
        "homogeneity": float(homogeneity_score(y, clusters)),
        "completeness": float(completeness_score(y, clusters)),
        "v_measure": float(v_measure_score(y, clusters)),
        "purity": purity(np.unique(y, return_inverse=True)[1], clusters),
        "num_clusters": float(k),
        "num_samples": float(y.size),
    }
    if k < y.size:
        result["silhouette_true_labels"] = float(silhouette_score(x, y, metric="cosine"))
    return result
