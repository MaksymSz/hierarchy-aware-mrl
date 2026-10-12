"""Future retrieval evaluation at each active prefix dimension."""

from torch import Tensor


def retrieval_metrics(
    query_embeddings: Tensor,
    corpus_embeddings: Tensor,
    query_labels: Tensor,
    corpus_labels: Tensor,
    *,
    ks: tuple[int, ...],
) -> dict[str, float]:
    """[Q,D]/[C,D] embeddings -> precision@k, recall@k, MRR.

    Use held-out queries and a disjoint corpus, primary category as relevance,
    cosine ranking and defined tie/zero-relevance rules. Process in chunks to
    avoid materializing an all-papers distance matrix. Policies are not yet coded.
    """
    raise NotImplementedError("Retrieval metrics are not implemented")
