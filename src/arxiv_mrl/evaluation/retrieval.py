"""Retrieval evaluation at each active prefix dimension."""

import torch
import torch.nn.functional as F
from torch import Tensor


def retrieval_metrics(
    query_embeddings: Tensor,
    corpus_embeddings: Tensor,
    query_labels: Tensor,
    corpus_labels: Tensor,
    *,
    ks: tuple[int, ...],
    chunk_size: int = 1024,
) -> dict[str, float]:
    """[Q,D]/[C,D] embeddings -> precision@k, recall@k, MRR.

    Held-out queries rank a disjoint corpus by cosine similarity (ties broken by
    lowest corpus index); a corpus item is relevant when its label equals the
    query's. Queries with no relevant corpus item are excluded from every metric
    and counted in ``num_queries_skipped``. Recall@k divides by all relevant corpus
    items; MRR is cut off at max(ks) and scores 0 when nothing relevant ranks
    inside that cut-off. Queries are processed in chunks, so only a
    [chunk_size, C] similarity block is ever materialized.
    """
    if not ks or any(k < 1 for k in ks):
        raise ValueError("ks must contain positive integers")
    if query_embeddings.ndim != 2 or corpus_embeddings.ndim != 2:
        raise ValueError("embeddings must be 2-D")
    if query_embeddings.size(1) != corpus_embeddings.size(1):
        raise ValueError("query and corpus embeddings must share a dimension")
    if query_embeddings.size(0) != query_labels.numel():
        raise ValueError("query embeddings and labels differ in length")
    if corpus_embeddings.size(0) != corpus_labels.numel():
        raise ValueError("corpus embeddings and labels differ in length")
    if corpus_embeddings.size(0) == 0 or query_embeddings.size(0) == 0:
        raise ValueError("queries and corpus must be non-empty")

    depth = min(max(ks), corpus_embeddings.size(0))
    corpus = F.normalize(corpus_embeddings.float(), dim=-1)
    queries = F.normalize(query_embeddings.float(), dim=-1)
    relevant_total = torch.bincount(corpus_labels, minlength=int(query_labels.max()) + 1)

    precision = {k: 0.0 for k in ks}
    recall = {k: 0.0 for k in ks}
    reciprocal_rank = 0.0
    evaluated = skipped = 0
    for start in range(0, queries.size(0), chunk_size):
        chunk = queries[start : start + chunk_size]
        labels = query_labels[start : start + chunk_size]
        n_relevant = relevant_total[labels.clamp_max(relevant_total.numel() - 1)]
        n_relevant = torch.where(labels < relevant_total.numel(), n_relevant, 0)
        keep = n_relevant > 0
        skipped += int((~keep).sum())
        if not bool(keep.any()):
            continue
        chunk, labels, n_relevant = chunk[keep], labels[keep], n_relevant[keep]
        order = torch.sort(chunk @ corpus.T, dim=1, descending=True, stable=True).indices
        hits = (corpus_labels[order[:, :depth]] == labels.unsqueeze(1)).float()
        for k in ks:
            found = hits[:, : min(k, depth)].sum(dim=1)
            precision[k] += float((found / k).sum())
            recall[k] += float((found / n_relevant).sum())
        first = hits.argmax(dim=1)
        reciprocal_rank += float(
            torch.where(hits.max(dim=1).values > 0, 1.0 / (first + 1), 0.0).sum()
        )
        evaluated += labels.numel()

    if evaluated == 0:
        raise ValueError("No query has a relevant item in the corpus")
    result: dict[str, float] = {}
    for k in ks:
        result[f"precision@{k}"] = precision[k] / evaluated
        result[f"recall@{k}"] = recall[k] / evaluated
    result[f"mrr@{max(ks)}"] = reciprocal_rank / evaluated
    result["num_queries"] = float(evaluated)
    result["num_queries_skipped"] = float(skipped)
    return result
