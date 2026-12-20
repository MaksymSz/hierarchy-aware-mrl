"""Compute and cache train/val/test embeddings for every embedder in the grid."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from arxiv_mrl.benchmark.config import EmbedderSpec
from arxiv_mrl.data.fingerprint import fingerprint

if TYPE_CHECKING:
    from arxiv_mrl.utils.config import ProjectConfig

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")


@dataclass
class EmbeddingSet:
    """Full-width embeddings for every split plus how they were produced."""

    label: str
    train: NDArray[np.float32]
    val: NDArray[np.float32]
    test: NDArray[np.float32]
    nested: bool
    family: str
    latency_us_per_paper: float = float("nan")
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return int(self.train.shape[1])


def embedding_dir(run_dir: Path, label: str) -> Path:
    return run_dir / "embeddings" / label


def save_embedding_set(run_dir: Path, es: EmbeddingSet, fp: str, extra: dict[str, Any]) -> None:
    out = embedding_dir(run_dir, es.label)
    out.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        np.save(out / f"{split}.npy", getattr(es, split))
    meta = {
        "label": es.label,
        "dim": es.dim,
        "nested": es.nested,
        "family": es.family,
        "latency_us_per_paper": es.latency_us_per_paper,
        "rows": {s: int(getattr(es, s).shape[0]) for s in SPLITS},
        "fingerprint": fp,
        "created_at": datetime.now(UTC).isoformat(),
        **extra,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_embedding_set(
    run_dir: Path, label: str, *, expected_fp: str | None = None
) -> EmbeddingSet | None:
    """Memory-mapped read; ``None`` when absent or (if ``expected_fp``) stale."""
    out = embedding_dir(run_dir, label)
    meta_path = out / "meta.json"
    if not meta_path.is_file() or not all((out / f"{s}.npy").is_file() for s in SPLITS):
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if expected_fp is not None and meta.get("fingerprint") != expected_fp:
        return None
    arrays = {s: np.load(out / f"{s}.npy", mmap_mode="r") for s in SPLITS}
    return EmbeddingSet(
        label=label,
        train=arrays["train"],
        val=arrays["val"],
        test=arrays["test"],
        nested=bool(meta["nested"]),
        family=str(meta["family"]),
        latency_us_per_paper=float(meta.get("latency_us_per_paper", float("nan"))),
        meta=meta,
    )


def _manifest(config: ProjectConfig, root: Path) -> tuple[Path, pd.DataFrame]:
    path = root / config.data.processed_dir / "manifest.pkl"
    if not path.is_file():
        raise FileNotFoundError(f"Processed manifest missing: {path}; run `make preprocess`")
    frame: pd.DataFrame = pd.read_pickle(path)
    return path, frame


def split_texts(config: ProjectConfig, root: Path, view: str, split: str) -> list[str]:
    """Texts of one split, in tensor-cache row order.

    ``raw`` is title + abstract exactly as ``compose_text`` builds it; any other view is the
    persisted token list of that view joined by spaces.
    """
    _, frame = _manifest(config, root)
    rows = frame[frame["split"] == split].reset_index(drop=True)
    if view == "raw":
        return [
            f"{' '.join(str(t).split())}\n\n{' '.join(str(a).split())}"
            for t, a in zip(rows["title"], rows["abstract"], strict=True)
        ]
    path = root / config.data.processed_dir / "views" / f"{view}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"View {view!r} not found: {path}; run `preprocess --step views`")
    view_frame = pd.read_parquet(path, columns=["arxiv_id", "tokens"])
    by_id = {
        str(i): list(t) for i, t in zip(view_frame["arxiv_id"], view_frame["tokens"], strict=True)
    }
    missing = [i for i in rows["arxiv_id"] if str(i) not in by_id]
    if missing:
        raise ValueError(f"View {view!r} lacks {len(missing)} papers of split {split!r}")
    return [" ".join(by_id[str(i)]) for i in rows["arxiv_id"]]


def _spec_dict(spec: EmbedderSpec, seed: int) -> dict[str, Any]:
    return {**asdict(spec), "seed": seed}


def _embed_text(
    spec: EmbedderSpec, config: ProjectConfig, root: Path
) -> tuple[EmbeddingSet, dict[str, Any]]:
    from arxiv_mrl.embeddings.registry import build_embedder

    embedder = build_embedder(spec.name, config, spec.params)
    texts = {s: split_texts(config, root, spec.view, s) for s in SPLITS}
    logger.info("[%s] fitting on %d train texts (view=%s)", spec.label, len(texts["train"]), spec.view)
    embedder.fit(texts["train"])
    vectors: dict[str, NDArray[np.float32]] = {}
    latency = float("nan")
    for split in SPLITS:
        start = time.perf_counter()
        vectors[split] = np.asarray(embedder.encode(texts[split]), dtype=np.float32)
        if split == "test":
            latency = (time.perf_counter() - start) / max(len(texts["test"]), 1) * 1e6
    es = EmbeddingSet(
        spec.label,
        vectors["train"],
        vectors["val"],
        vectors["test"],
        nested=spec.is_nested(),
        family=embedder.family,
        latency_us_per_paper=latency,
    )
    return es, {"name": spec.name, "view": spec.view, "device": embedder.device}


class _RemappedLoader:
    """Iterates a loader, translating token ids into another vocabulary."""

    def __init__(self, loader: Any, remap: Any) -> None:
        self._loader, self._remap = loader, remap

    def __len__(self) -> int:
        return len(self._loader)

    def __iter__(self) -> Any:
        for batch in self._loader:
            yield {**batch, "token_ids": self._remap[batch["token_ids"]]}


def _embed_checkpoint(
    spec: EmbedderSpec, config: ProjectConfig, root: Path
) -> tuple[EmbeddingSet, dict[str, Any]]:
    import torch

    from arxiv_mrl.evaluation.evaluator import find_latest_checkpoint, load_checkpoint
    from arxiv_mrl.evaluation.extraction import extract_embeddings
    from arxiv_mrl.training.datamodule import ArxivDataModule
    from arxiv_mrl.utils.config import load_config

    exp_config = load_config(root, spec.experiment)
    ckpt = find_latest_checkpoint(root, exp_config)
    data = ArxivDataModule(exp_config, root)
    data.setup("test")
    device = torch.device(exp_config.training.device)
    model, meta = load_checkpoint(ckpt, exp_config, data, allow_remap=True)
    model.to(device)
    remap = meta.get("token_remap")
    vectors: dict[str, NDArray[np.float32]] = {}
    latency = float("nan")
    for split in SPLITS:
        loader = data._loader(split, shuffle=False)
        if remap is not None:
            loader = _RemappedLoader(loader, remap)
        tensor, per_paper = extract_embeddings(model, loader, device)
        vectors[split] = tensor.numpy().astype(np.float32)
        if split == "test":
            latency = per_paper
    nested = exp_config.experiment.representation == "matryoshka"
    es = EmbeddingSet(
        spec.label,
        vectors["train"],
        vectors["val"],
        vectors["test"],
        nested=spec.nested if spec.nested is not None else nested,
        family="neural",
        latency_us_per_paper=latency,
    )
    extra: dict[str, Any] = {"name": spec.name, "checkpoint": str(ckpt), "experiment": spec.experiment}
    if remap is not None:
        extra["token_remap"] = {
            "checkpoint_vocab_size": len(meta["vocabulary"]),
            "data_vocab_size": len(data.vocabulary),
            "word_type_overlap": meta["remap_vocab_overlap"],
        }
    return es, extra


def embedding_fingerprint(spec: EmbedderSpec, config: ProjectConfig, root: Path) -> str:
    """Hash of everything that decides the embedding values."""
    inputs = [root / config.data.processed_dir / "manifest.pkl"]
    if spec.is_checkpoint:
        from arxiv_mrl.evaluation.evaluator import find_latest_checkpoint
        from arxiv_mrl.utils.config import load_config

        inputs.append(find_latest_checkpoint(root, load_config(root, spec.experiment)))
    elif spec.view != "raw":
        inputs.append(root / config.data.processed_dir / "views" / f"{spec.view}.parquet")
    return fingerprint(inputs, _spec_dict(spec, config.training.seed))


def build_embedding_set(
    spec: EmbedderSpec,
    config: ProjectConfig,
    root: Path,
    run_dir: Path,
    *,
    force: bool = False,
) -> EmbeddingSet:
    """Return cached embeddings when still valid, else compute and store them."""
    if spec.is_adapter:
        # Adapters train on a stored base embedding (see training.adapter), not on text.
        from arxiv_mrl.training.adapter import fit_adapter_spec

        fit_adapter_spec(root, spec, run_dir, force=force)
        stored = load_embedding_set(run_dir, spec.label)
        assert stored is not None
        return stored
    fp = embedding_fingerprint(spec, config, root)
    if not force:
        cached = load_embedding_set(run_dir, spec.label, expected_fp=fp)
        if cached is not None:
            logger.info("[%s] embeddings up to date (%s)", spec.label, fp)
            return cached
    es, extra = _embed_checkpoint(spec, config, root) if spec.is_checkpoint else _embed_text(
        spec, config, root
    )
    save_embedding_set(run_dir, es, fp, extra)
    logger.info("[%s] stored %d-d embeddings in %s", spec.label, es.dim, embedding_dir(run_dir, spec.label))
    return es
