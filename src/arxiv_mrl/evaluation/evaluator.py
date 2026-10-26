"""Checkpoint evaluation producing common, comparable result artifacts."""

import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from arxiv_mrl.data.dataset import PaperBatch
from arxiv_mrl.evaluation.clustering import clustering_metrics
from arxiv_mrl.evaluation.metrics import (
    classification_metrics,
    hierarchical_consistency,
    predicted_paths,
)
from arxiv_mrl.evaluation.retrieval import retrieval_metrics
from arxiv_mrl.models.mrl import PaperClassifier
from arxiv_mrl.training.datamodule import ArxivDataModule
from arxiv_mrl.training.module import CHECKPOINT_KEY, build_classifier
from arxiv_mrl.utils.config import ProjectConfig

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
TOP_K_CATEGORY = 3
CLUSTER_LEVELS = ("group", "archive", "category")
_DEVICES = {"cpu": "cpu", "cuda": "cuda", "mps": "mps"}


def find_latest_checkpoint(root: Path, config: ProjectConfig) -> Path:
    """Best checkpoint of the newest run of this experiment, per its fit_summary.json."""
    runs = root / config.training.output_dir / config.experiment.name
    summaries = sorted(runs.glob("*/results/fit_summary.json")) if runs.exists() else []
    if not summaries:
        raise FileNotFoundError(
            f"No trained run for {config.experiment.name!r} under {runs}; run `make train` "
            "or pass --checkpoint"
        )
    summary = json.loads(summaries[-1].read_text(encoding="utf-8"))
    return Path(summaries[-1].parents[1] / summary["best_checkpoint"])


def load_checkpoint(path: Path, config: ProjectConfig) -> tuple[PaperClassifier, dict[str, Any]]:
    """Rebuild the classifier from a checkpoint written by `Trainer.fit` and its metadata.

    Checkpoints are pickles; only load files produced by your own training runs.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    meta = ckpt.get(CHECKPOINT_KEY)
    if meta is None:
        raise ValueError(f"{path} lacks {CHECKPOINT_KEY!r} metadata; not a Trainer.fit checkpoint")
    saved = meta["config"]
    current = config.to_dict()
    for section in ("experiment", "model"):
        if saved[section] != current[section]:
            raise ValueError(
                f"Checkpoint {section} config differs from the requested experiment "
                f"{config.experiment.name!r}; pass the matching --experiment"
            )
    label_maps = meta["label_maps"]
    class_counts = {lvl: len(label_maps[lvl]) for lvl in config.experiment.head_levels}
    model = build_classifier(config, len(meta["vocabulary"]), class_counts)
    state = {
        k.removeprefix("model."): v for k, v in ckpt["state_dict"].items() if k.startswith("model.")
    }
    model.load_state_dict(state)
    return model.eval(), meta


@torch.inference_mode()
def _infer(
    model: PaperClassifier, loader: DataLoader[PaperBatch], device: torch.device
) -> dict[str, Any]:
    """One pass: full embeddings, per-width predictions, top-k category hits and timing."""
    out: dict[str, Any] = {
        "embeddings": [],
        "targets": defaultdict(list),
        "masks": defaultdict(list),
    }
    preds: dict[int, dict[str, list[Tensor]]] = {d: defaultdict(list) for d in model.dimensions}
    top_k_hits: dict[int, list[Tensor]] = {d: [] for d in model.dimensions}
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

        out["embeddings"].append(embedding.cpu())
        for level, target in batch["targets"].items():
            out["targets"][level].append(target)
            out["masks"][level].append(batch["target_mask"][level])
        for dim, per_level in logits.items():
            for level, level_logits in per_level.items():
                preds[dim][level].append(level_logits.argmax(dim=-1).cpu())
            if "category" in per_level:
                k = min(TOP_K_CATEGORY, per_level["category"].size(1))
                top = per_level["category"].topk(k, dim=-1).indices.cpu()
                top_k_hits[dim].append(top == batch["targets"]["category"].unsqueeze(1))
    return {
        "embeddings": torch.cat(out["embeddings"]),
        "targets": {k: torch.cat(v) for k, v in out["targets"].items()},
        "masks": {k: torch.cat(v).bool() for k, v in out["masks"].items()},
        "preds": {d: {k: torch.cat(v) for k, v in p.items()} for d, p in preds.items()},
        "top_k_hits": {d: torch.cat(v).any(dim=1) for d, v in top_k_hits.items()},
        "latency_us_per_paper": elapsed / papers * 1e6,
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def evaluate(config: ProjectConfig, root: Path, checkpoint: Path | None = None) -> Path:
    """Evaluate a real checkpoint and return results/metrics.json; never use random scores.

    Scores the held-out test split at every active prefix width: category accuracy,
    top-3 accuracy, macro/micro F1, group accuracy and hierarchical consistency
    (hierarchy-aware experiments only), cosine retrieval of test papers against the
    train corpus, k-means cluster quality of the test embeddings against the group,
    archive and category labels (every experiment), embedding size and inference latency.
    """
    ckpt_path = checkpoint or find_latest_checkpoint(root, config)
    model, meta = load_checkpoint(ckpt_path, config)
    exp = config.experiment

    data = ArxivDataModule(config, root)
    data.setup("test")
    if "test" not in data.datasets or len(data.datasets["test"]) == 0:
        raise FileNotFoundError(f"No cached test tensors in {data.paths.tensors('test')}")
    if data.label_maps != meta["label_maps"] or data.vocabulary != meta["vocabulary"]:
        raise ValueError(
            "Processed vocabulary/label maps differ from those used for training; "
            "re-run preprocessing and training together"
        )
    assert data.taxonomy is not None
    device = torch.device(_DEVICES[config.training.device])
    model.to(device)

    test = _infer(model, data.test_dataloader(), device)
    corpus = _infer(model, data._loader("train", shuffle=False), device)

    id_to_label = {lvl: {i: n for n, i in m.items()} for lvl, m in data.label_maps.items()}
    valid = test["masks"]["category"]
    if not bool(valid.any()):
        raise ValueError("Test split has no samples with a category label")
    corpus_valid = corpus["masks"]["category"]
    num_categories = len(data.label_maps["category"])

    widths: dict[str, Any] = {}
    for dim in model.dimensions:
        pred = test["preds"][dim]
        entry: dict[str, Any] = classification_metrics(
            pred["category"][valid], test["targets"]["category"][valid], num_classes=num_categories
        )
        entry["top3_accuracy"] = float(test["top_k_hits"][dim][valid].float().mean())
        if exp.hierarchy_aware:
            group_valid = test["masks"]["group"]
            if bool(group_valid.any()):
                hits = pred["group"] == test["targets"]["group"]
                entry["group_accuracy"] = float(hits[group_valid].float().mean())
            paths = predicted_paths(
                pred["group"].tolist(),
                pred["archive"].tolist(),
                pred["category"].tolist(),
                id_to_label,
                data.taxonomy,
            )
            entry["hierarchical_consistency"] = hierarchical_consistency(paths, data.taxonomy)
        entry["retrieval"] = retrieval_metrics(
            test["embeddings"][valid][:, :dim],
            corpus["embeddings"][corpus_valid][:, :dim],
            test["targets"]["category"][valid],
            corpus["targets"]["category"][corpus_valid],
            ks=config.training.retrieval_k,
        )
        entry["clustering"] = {}
        for level in CLUSTER_LEVELS:
            level_valid = test["masks"][level]
            labels = test["targets"][level][level_valid]
            if labels.unique().numel() < 2:
                continue  # nothing to cluster against at this level
            entry["clustering"][level] = clustering_metrics(
                test["embeddings"][level_valid][:, :dim], labels, seed=config.training.seed
            )
        entry["embedding_bytes_per_paper"] = dim * 4  # float32
        widths[str(dim)] = entry

    run_dir = ckpt_path.resolve().parents[1]
    results = {
        "schema_version": SCHEMA_VERSION,
        "experiment": exp.name,
        "representation": exp.representation,
        "hierarchy_aware": exp.hierarchy_aware,
        "checkpoint": str(ckpt_path.resolve().relative_to(run_dir)),
        "split": "test",
        "num_test_papers": int(test["embeddings"].size(0)),
        "num_labeled_test_papers": int(valid.sum()),
        "retrieval_corpus": {"split": "train", "num_papers": int(corpus_valid.sum())},
        "clustering": {
            "split": "test",
            "algorithm": "kmeans",
            "k": "distinct labels present at each level",
            "seed": config.training.seed,
        },
        "latency_us_per_paper": test["latency_us_per_paper"],
        "latency_device": device.type,
        "widths": widths,
        "provenance": meta.get("provenance", {}),
    }
    out_dir = run_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "metrics.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Wrote %s", out_path)
    return out_path
