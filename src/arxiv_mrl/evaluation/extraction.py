"""Embedding extraction: full-width vectors (plus trained-head outputs) for train and test."""

import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from arxiv_mrl.data.dataset import PaperBatch
from arxiv_mrl.embeddings.base import Embedder
from arxiv_mrl.models.encoder import BiGRUAttentionEncoder
from arxiv_mrl.models.mrl import PaperClassifier

TOP_K_CATEGORY = 3


@dataclass(frozen=True)
class Extraction:
    """Everything scoring needs from one model, independent of how it was produced.

    ``train``/``test`` are full-width [N, D] embeddings (a width ``d`` is the prefix ``[:, :d]``).
    ``head_preds`` / ``head_topk`` hold the *test* outputs of trained heads per width (neural
    models only): level -> predicted ids, and category top-k ids [N, k].
    """

    train: Tensor
    test: Tensor
    head_preds: dict[int, dict[str, Tensor]]
    head_topk: dict[int, Tensor]
    latency_us_per_paper: float
    device: str

    @property
    def dim(self) -> int:
        return int(self.test.size(1))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def _infer(
    model: PaperClassifier, loader: DataLoader[PaperBatch], device: torch.device
) -> tuple[Tensor, dict[int, dict[str, Tensor]], dict[int, Tensor], float]:
    """One pass: full embeddings, per-width head predictions, category top-k and timing."""
    embeddings: list[Tensor] = []
    preds: dict[int, dict[str, list[Tensor]]] = {d: defaultdict(list) for d in model.dimensions}
    top_k: dict[int, list[Tensor]] = {d: [] for d in model.dimensions}
    elapsed, papers = 0.0, 0
    for i, batch in enumerate(loader):
        tokens = batch["token_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        if i == 0:  # warm-up, excluded from timing
            model(tokens, mask)
        _sync(device)
        t0 = time.perf_counter()
        embedding = model.embed(tokens, mask)
        logits = model.heads(model.prefixes(embedding))
        _sync(device)
        elapsed += time.perf_counter() - t0
        papers += tokens.size(0)

        embeddings.append(embedding.cpu())
        for dim, per_level in logits.items():
            for level, level_logits in per_level.items():
                preds[dim][level].append(level_logits.argmax(dim=-1).cpu())
            if "category" in per_level:
                k = min(TOP_K_CATEGORY, per_level["category"].size(1))
                top_k[dim].append(per_level["category"].topk(k, dim=-1).indices.cpu())
    return (
        torch.cat(embeddings),
        {d: {k: torch.cat(v) for k, v in p.items()} for d, p in preds.items()},
        {d: torch.cat(v) for d, v in top_k.items()},
        elapsed / papers * 1e6,
    )


def extract_embeddings(
    model: PaperClassifier, loader: DataLoader[PaperBatch], device: torch.device
) -> tuple[Tensor, float]:
    """Full-width embeddings [N, D] of one loader (any split) and latency in us per paper."""
    embeddings, _, _, latency = _infer(model, loader, device)
    return embeddings, latency


def extract_neural(
    model: PaperClassifier,
    test_loader: DataLoader[PaperBatch],
    train_loader: DataLoader[PaperBatch],
    device: torch.device,
) -> Extraction:
    test, preds, top_k, latency = _infer(model, test_loader, device)
    train, *_ = _infer(model, train_loader, device)
    return Extraction(train, test, preds, top_k, latency, device.type)


@torch.inference_mode()
def extract_encoder(
    encoder: BiGRUAttentionEncoder,
    test_loader: DataLoader[PaperBatch],
    train_loader: DataLoader[PaperBatch],
    device: torch.device,
) -> Extraction:
    """Embeddings from a bare (e.g. contrastively pre-trained) encoder; there are no heads, so
    every width is later scored with a linear probe."""
    encoder.eval()

    def run(loader: DataLoader[PaperBatch]) -> tuple[Tensor, float]:
        embeddings: list[Tensor] = []
        elapsed, papers = 0.0, 0
        for i, batch in enumerate(loader):
            tokens = batch["token_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            if i == 0:  # warm-up, excluded from timing
                encoder(tokens, mask)
            _sync(device)
            t0 = time.perf_counter()
            embedding = encoder(tokens, mask)
            _sync(device)
            elapsed += time.perf_counter() - t0
            papers += tokens.size(0)
            embeddings.append(embedding.cpu())
        return torch.cat(embeddings), elapsed / papers * 1e6

    test, latency = run(test_loader)
    train, _ = run(train_loader)
    return Extraction(train, test, {}, {}, latency, device.type)


def extract_text(
    embedder: Embedder, train_texts: Sequence[str], test_texts: Sequence[str]
) -> Extraction:
    """Fit on the train texts only. Latency covers the full text -> vector path for the test set."""
    embedder.fit(train_texts)
    train = torch.from_numpy(embedder.encode(train_texts))
    start = time.perf_counter()
    test = torch.from_numpy(embedder.encode(test_texts))
    latency = (time.perf_counter() - start) / max(len(test_texts), 1) * 1e6
    return Extraction(train, test, {}, {}, latency, embedder.device)


def save_embeddings(extraction: Extraction, directory: Path) -> None:
    """Write full-width embeddings as .npy artifacts for downstream analysis."""
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "train.npy", extraction.train.numpy())
    np.save(directory / "test.npy", extraction.test.numpy())
