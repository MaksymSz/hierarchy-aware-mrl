"""Name -> embedder factory for the benchmark's baseline models."""

from arxiv_mrl.embeddings.base import Embedder
from arxiv_mrl.embeddings.huggingface import HuggingFaceEmbedder
from arxiv_mrl.embeddings.sparse import bow_svd, tfidf_svd
from arxiv_mrl.embeddings.word2vec import Word2VecEmbedder
from arxiv_mrl.utils.config import ProjectConfig

EMBEDDERS = ("bow_svd", "tfidf_svd", "w2v", "minilm")


def build_embedder(name: str, config: ProjectConfig) -> Embedder:
    seed = config.training.seed
    if name == "bow_svd":
        return bow_svd(seed)
    if name == "tfidf_svd":
        return tfidf_svd(seed)
    if name == "w2v":
        return Word2VecEmbedder(vector_size=config.model.embedding_dim, seed=seed)
    if name == "minilm":
        return HuggingFaceEmbedder(device=config.training.device)
    raise ValueError(f"Unknown embedder {name!r}; choose from {EMBEDDERS}")
