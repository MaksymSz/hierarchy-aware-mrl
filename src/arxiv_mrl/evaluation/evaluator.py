"""Checkpoint and baseline-embedder evaluation producing common, comparable result artifacts."""

import json
import logging
import shutil
from pathlib import Path
from typing import Any

import torch

from arxiv_mrl.data.fingerprint import fingerprint
from arxiv_mrl.embeddings.registry import build_embedder
from arxiv_mrl.evaluation.corpus import LEVELS, collect_labels, load_split_texts
from arxiv_mrl.evaluation.extraction import (
    Extraction,
    extract_encoder,
    extract_neural,
    extract_text,
    save_embeddings,
)
from arxiv_mrl.evaluation.plots import per_category_f1_table, write_plots
from arxiv_mrl.evaluation.scoring import ScoringContext, score_widths
from arxiv_mrl.evaluation.tracking import log_to_mlflow
from arxiv_mrl.models.encoder import BiGRUAttentionEncoder
from arxiv_mrl.models.mrl import PaperClassifier
from arxiv_mrl.training.datamodule import ArxivDataModule
from arxiv_mrl.training.module import CHECKPOINT_KEY, PaperLightningModule
from arxiv_mrl.training.pretrain import (
    find_latest_pretrain_checkpoint,
    load_pretrained_encoder_state,
    pretrain_run_name,
)
from arxiv_mrl.utils.config import ProjectConfig

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 2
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


def _model_sections_compatible(saved: dict[str, Any], current: dict[str, Any]) -> bool:
    """Model settings agree on every key both sides know; keys only one side has are ignored.

    Newer training code adds model fields (e.g. transformer settings) that do not affect a
    recurrent encoder, and older checkpoints lack fields added later.
    """
    return all(saved[key] == current[key] for key in saved.keys() & current.keys())


def _token_remap(source: dict[str, int], target: dict[str, int]) -> torch.Tensor:
    """Lookup table: id in the ``source`` vocabulary -> id of the same word in ``target``.

    Words the target does not know map to ``<unk>`` (1); ``<pad>`` stays 0.
    """
    lut = torch.ones(max(source.values()) + 1, dtype=torch.long)
    for word, idx in source.items():
        lut[idx] = target.get(word, 1)
    lut[0] = 0
    return lut


def load_checkpoint(
    path: Path, config: ProjectConfig, data: ArxivDataModule, *, allow_remap: bool = False
) -> tuple[PaperClassifier, dict[str, Any]]:
    """Rebuild the model through Lightning's ``load_from_checkpoint`` and return it with metadata.

    ``data`` must be set up: the loss buffers (class weights, taxonomy matrix) are part of the
    checkpoint's state dict, so the module is rebuilt with the same inputs training used.
    Checkpoints are pickles; only load files produced by your own training runs.

    With ``allow_remap`` a checkpoint trained on a different vocabulary or label set is still
    loaded (it is rebuilt from its own saved vocabulary and labels) and ``meta["token_remap"]``
    holds the table translating this data's token ids into the checkpoint's vocabulary. That is
    only valid for extracting embeddings; head predictions would be in the checkpoint's labels.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    meta = ckpt.get(CHECKPOINT_KEY)
    if meta is None:
        raise ValueError(f"{path} lacks {CHECKPOINT_KEY!r} metadata; not a Trainer.fit checkpoint")
    saved, current = meta["config"], config.to_dict()
    if saved["experiment"] != current["experiment"] or not _model_sections_compatible(
        saved["model"], current["model"]
    ):
        raise ValueError(
            "Checkpoint experiment/model config differs from the requested experiment "
            f"{config.experiment.name!r}; pass the matching --experiment"
        )
    same_data = data.label_maps == meta["label_maps"] and data.vocabulary == meta["vocabulary"]
    if not same_data and not allow_remap:
        raise ValueError(
            "Processed vocabulary/label maps differ from those used for training; "
            "re-run preprocessing and training together"
        )
    assert data.taxonomy is not None
    class_weights = data.class_weights
    taxonomy = data.taxonomy
    if not same_data:
        taxonomy = taxonomy.with_archive_labels(meta["label_maps"]["category"])
        class_weights = {
            key.removeprefix("loss_fn.weights_"): torch.ones(tensor.shape)
            for key, tensor in ckpt["state_dict"].items()
            if key.startswith("loss_fn.weights_")
        }
        lut = _token_remap(data.vocabulary, meta["vocabulary"])
        kept = sum(1 for word in data.vocabulary if word in meta["vocabulary"])
        meta = {
            **meta,
            "token_remap": lut,
            "remap_vocab_overlap": kept / max(len(data.vocabulary), 1),
        }
        logger.warning(
            "Checkpoint vocabulary (%d) differs from the data (%d): remapping tokens, %.1f%% of "
            "the data's word types exist in the checkpoint vocabulary",
            len(meta["vocabulary"]),
            len(data.vocabulary),
            100 * meta["remap_vocab_overlap"],
        )
    module = PaperLightningModule.load_from_checkpoint(
        path,
        map_location="cpu",
        weights_only=False,
        config=config,
        vocabulary=meta["vocabulary"],
        label_maps=meta["label_maps"],
        taxonomy=taxonomy,
        class_weights=class_weights,
        provenance=meta.get("provenance"),
    )
    return module.model.eval(), meta


def _write_json(path: Path, results: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Wrote %s", path)


def evaluate(
    config: ProjectConfig,
    root: Path,
    checkpoint: Path | None = None,
    embedder: str | None = None,
    plots: bool | None = None,
    pretrained: Path | str | None = None,
) -> Path:
    """Evaluate a trained checkpoint, a pre-trained backbone or a baseline embedder.

    Never uses random scores. ``pretrained`` is a contrastive pre-training checkpoint (or
    ``"latest"``): its bare encoder has no heads, so every width is scored with a linear probe
    and the results are named ``pretrain-<experiment>``.

    Scores the held-out test split at every evaluation width ``d`` (the prefix ``[:d]``):
    category accuracy, top-3 accuracy, macro/micro F1, group accuracy and hierarchical
    consistency (when group/archive/category are all predicted), cosine retrieval of test
    papers against the train corpus, and k-means cluster quality. Widths with a trained head
    use it; every other width (all baseline widths, the untrained widths of an MRL model)
    uses a linear probe fitted on the train embeddings. Embedders narrower than a width skip it.

    Writes ``<results_dir>/<model>/metrics.json`` and logs to MLflow. For a checkpoint the
    metrics are also written to the run's ``results/`` directory, and that path is returned.
    Unless disabled (``plots=False`` or ``evaluation.plots: false``; ``plots`` overrides the
    config) it also writes PNG plots to a ``plots/`` directory next to each metrics file.
    """
    if sum(x is not None for x in (checkpoint, embedder, pretrained)) > 1:
        raise ValueError(
            "Pass either a checkpoint, an embedder or a pretrained encoder, not several"
        )
    text_model = build_embedder(embedder, config) if embedder is not None else None
    ckpt_path = None
    if pretrained is not None:
        ckpt_path = (
            find_latest_pretrain_checkpoint(root, config)
            if str(pretrained) == "latest"
            else Path(pretrained)
        )
    elif text_model is None:
        ckpt_path = checkpoint or find_latest_checkpoint(root, config)
    exp, ev = config.experiment, config.evaluation

    data = ArxivDataModule(config, root)
    data.setup("test")
    if "test" not in data.datasets or len(data.datasets["test"]) == 0:
        raise FileNotFoundError(f"No cached test tensors in {data.paths.tensors('test')}")
    assert data.taxonomy is not None
    train_labels = collect_labels(data.datasets["train"])
    test_labels = collect_labels(data.datasets["test"])
    if not bool(test_labels.masks["category"].any()):
        raise ValueError("Test split has no samples with a category label")

    extraction: Extraction
    levels: tuple[str, ...]
    neural_meta: dict[str, Any] = {}
    if pretrained is not None:
        assert ckpt_path is not None
        device = torch.device(_DEVICES[config.training.device])
        encoder = BiGRUAttentionEncoder(config.model, len(data.vocabulary))
        encoder.load_state_dict(load_pretrained_encoder_state(ckpt_path, config, data.vocabulary))
        encoder.to(device)
        logger.info("Evaluating pre-trained backbone %s with linear probes", ckpt_path)
        extraction = extract_encoder(
            encoder, data.test_dataloader(), data._loader("train", shuffle=False), device
        )
        levels, dims = LEVELS, ev.dimensions
        model_name, family = pretrain_run_name(exp.name), "neural"
        neural_meta = {
            "experiment": exp.name,
            "stage": "pretrain",
            "checkpoint": str(ckpt_path.resolve().relative_to(ckpt_path.resolve().parents[1])),
        }
        provenance = {"split_sizes": {s: len(d) for s, d in data.datasets.items()}}
    elif text_model is None:
        assert ckpt_path is not None
        device = torch.device(_DEVICES[config.training.device])
        model, meta = load_checkpoint(ckpt_path, config, data)
        model.to(device)
        extraction = extract_neural(
            model, data.test_dataloader(), data._loader("train", shuffle=False), device
        )
        levels = exp.head_levels
        dims = ev.dimensions if exp.representation == "matryoshka" else exp.active_dimensions
        model_name, family = exp.name, "neural"
        run_dir = ckpt_path.resolve().parents[1]
        neural_meta = {
            "experiment": exp.name,
            "representation": exp.representation,
            "hierarchy_aware": exp.hierarchy_aware,
            "checkpoint": str(ckpt_path.resolve().relative_to(run_dir)),
        }
        provenance = meta.get("provenance", {})
    else:
        extraction = extract_text(
            text_model,
            load_split_texts(data.paths, "train", expected=len(data.datasets["train"])),
            load_split_texts(data.paths, "test", expected=len(data.datasets["test"])),
        )
        levels, dims = LEVELS, ev.dimensions
        model_name, family = text_model.name, text_model.family
        provenance = {"split_sizes": {s: len(d) for s, d in data.datasets.items()}}

    ctx = ScoringContext(
        levels=levels,
        dimensions=dims,
        id_to_label={lvl: {i: n for n, i in m.items()} for lvl, m in data.label_maps.items()},
        taxonomy=data.taxonomy,
        num_categories=len(data.label_maps["category"]),
        retrieval_k=config.training.retrieval_k,
        seed=config.training.seed,
        probe_c=ev.probe_c,
        probe_max_iter=ev.probe_max_iter,
    )
    predictions: dict[int, dict[str, torch.Tensor]] = {}
    widths = score_widths(extraction, train_labels, test_labels, ctx, predictions)
    results: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model": model_name,
        "model_family": family,
        **neural_meta,
        "split": "test",
        "num_test_papers": int(extraction.test.size(0)),
        "num_labeled_test_papers": int(test_labels.masks["category"].sum()),
        "retrieval_corpus": {
            "split": "train",
            "num_papers": int(train_labels.masks["category"].sum()),
        },
        "clustering": {
            "split": "test",
            "algorithm": "kmeans",
            "k": "distinct labels present at each level",
            "seed": config.training.seed,
        },
        "latency_us_per_paper": extraction.latency_us_per_paper,
        "latency_device": extraction.device,
        "widths": widths,
        "provenance": provenance,
    }

    standard = root / ev.results_dir / model_name / "metrics.json"
    _write_json(standard, results)
    primary = standard
    if ckpt_path is not None:
        primary = ckpt_path.resolve().parents[1] / "results" / "metrics.json"
        _write_json(primary, results)
    save_embeddings(extraction, root / ev.embeddings_dir / model_name)
    plot_files: list[Path] = []
    if ev.plots if plots is None else plots:
        plot_files = write_plots(
            results,
            extraction,
            predictions,
            train_labels,
            test_labels,
            ctx,
            standard.parent / "plots",
        )
        if ckpt_path is not None and plot_files:
            shutil.copytree(standard.parent / "plots", primary.parent / "plots", dirs_exist_ok=True)
    paths = data.paths
    dataset_fp = fingerprint(
        [paths.manifest, paths.vocabulary, paths.label_maps, paths.taxonomy], config.data
    )
    log_to_mlflow(
        results,
        standard,
        root,
        config,
        plot_files,
        provenance={"dataset_fingerprint": dataset_fp, **provenance},
        category_f1=per_category_f1_table(
            results, extraction, predictions, train_labels, test_labels, ctx
        ),
        checkpoint=ckpt_path,
    )
    return primary
