"""Self-supervised contrastive pre-training of the encoder, and its hand-off to fine-tuning.

Two augmented views of each training paper (random crop + token dropout, plus the
encoder's own dropout noise) are positives; the other papers in the batch are negatives.
No labels are used. The InfoNCE loss is applied to every active Matryoshka prefix.
"""

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypedDict

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from arxiv_mrl.models.encoder import build_encoder
from arxiv_mrl.training.datamodule import ArxivDataModule, CachedTensorDataset
from arxiv_mrl.training.losses import ContrastiveLoss
from arxiv_mrl.training.trainer import _ACCELERATORS, Trainer, _flatten
from arxiv_mrl.utils.config import ModelConfig, PretrainConfig, ProjectConfig, section_matches
from arxiv_mrl.utils.experiment import create_run
from arxiv_mrl.utils.reproducibility import (
    capture_rng_state,
    restore_rng_state,
    seed_everything,
    seed_worker,
)

logger = logging.getLogger(__name__)

CHECKPOINT_KEY = "arxiv_mrl"
STAGE = "pretrain"


def pretrain_run_name(experiment: str) -> str:
    return f"pretrain-{experiment}"


UNK_ID = 1  # vocabulary index of <unk>; 0 is <pad>


def _randint(low: int, high: int, generator: torch.Generator | None) -> int:
    """Uniform integer in [low, high] inclusive."""
    return int(torch.randint(low, high + 1, (1,), generator=generator))


def _span_length(length: int, cfg: PretrainConfig, generator: torch.Generator | None) -> int:
    ratio = cfg.crop_min_ratio + (cfg.crop_max_ratio - cfg.crop_min_ratio) * float(
        torch.rand(1, generator=generator)
    )
    return min(length, max(1, round(ratio * length)))


def crop_pair(
    tokens: Tensor, cfg: PretrainConfig, generator: torch.Generator | None = None
) -> tuple[Tensor, Tensor]:
    """Two contiguous crops of one paper.

    With probability ``disjoint_prob`` the crops do not overlap (sizes are shrunk
    proportionally if they would not fit), so matching them requires topical rather
    than lexical overlap; otherwise each crop is drawn independently.
    """
    length = tokens.numel()
    if length < 2:
        return tokens, tokens
    size1, size2 = _span_length(length, cfg, generator), _span_length(length, cfg, generator)
    if float(torch.rand(1, generator=generator)) < cfg.disjoint_prob:
        if size1 + size2 > length:
            size1 = max(1, size1 * length // (size1 + size2))
            size2 = max(1, min(size2, length - size1))
        slack = length - size1 - size2
        lead = _randint(0, slack, generator)
        gap = _randint(0, slack - lead, generator)
        first = tokens[lead : lead + size1]
        second = tokens[lead + size1 + gap : lead + size1 + gap + size2]
        if float(torch.rand(1, generator=generator)) < 0.5:
            first, second = second, first
        return first, second
    start1 = _randint(0, length - size1, generator)
    start2 = _randint(0, length - size2, generator)
    return tokens[start1 : start1 + size1], tokens[start2 : start2 + size2]


def perturb_tokens(
    tokens: Tensor, cfg: PretrainConfig, generator: torch.Generator | None = None
) -> Tensor:
    """Local shuffle, then ``<unk>`` masking, then deletion; always keeps one token."""
    out = tokens
    if cfg.shuffle_window > 1 and out.numel() > 1:
        w = cfg.shuffle_window
        order = torch.cat(
            [
                start + torch.randperm(min(w, out.numel() - start), generator=generator)
                for start in range(0, out.numel(), w)
            ]
        )
        out = out[order]
    if cfg.token_mask > 0 and out.numel() > 1:
        out = out.masked_fill(torch.rand(out.numel(), generator=generator) < cfg.token_mask, UNK_ID)
    if cfg.token_dropout > 0 and out.numel() > 1:
        keep = torch.rand(out.numel(), generator=generator) >= cfg.token_dropout
        if not bool(keep.any()):
            keep[_randint(0, out.numel() - 1, generator)] = True
        out = out[keep]
    return out


def make_views(
    tokens: Tensor, cfg: PretrainConfig, generator: torch.Generator | None = None
) -> tuple[Tensor, Tensor]:
    """Two augmented views of one paper. ``generator=None`` uses the global torch RNG."""
    crop1, crop2 = crop_pair(tokens, cfg, generator)
    return perturb_tokens(crop1, cfg, generator), perturb_tokens(crop2, cfg, generator)


class ViewPair(TypedDict):
    view1: Tensor
    view2: Tensor


class ViewBatch(TypedDict):
    token_ids1: Tensor
    mask1: Tensor
    token_ids2: Tensor
    mask2: Tensor


class ContrastiveViewDataset(Dataset[ViewPair]):
    """Two augmented views of each cached paper. Labels are never read.

    ``seed`` fixes the augmentation per index (validation); ``None`` draws fresh views
    on every access (training).
    """

    def __init__(self, base: CachedTensorDataset, cfg: PretrainConfig, seed: int | None) -> None:
        self.base = base
        self.cfg = cfg
        self.seed = seed

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> ViewPair:
        tokens = self.base[index]["token_ids"]
        generator = None
        if self.seed is not None:
            generator = torch.Generator().manual_seed(self.seed * 1_000_003 + index)
        view1, view2 = make_views(tokens, self.cfg, generator)
        return ViewPair(view1=view1, view2=view2)


def collate_views(batch: Sequence[ViewPair]) -> ViewBatch:
    def pad(key: str) -> tuple[Tensor, Tensor]:
        seqs = [item[key] for item in batch]  # type: ignore[literal-required]
        ids = pad_sequence(seqs, batch_first=True, padding_value=0)
        mask = pad_sequence(
            [torch.ones(s.numel(), dtype=torch.bool) for s in seqs], batch_first=True
        )
        return ids, mask

    ids1, mask1 = pad("view1")
    ids2, mask2 = pad("view2")
    return ViewBatch(token_ids1=ids1, mask1=mask1, token_ids2=ids2, mask2=mask2)


class ContrastiveDataModule(pl.LightningDataModule):
    """Train/val view loaders over the cached training and validation splits only."""

    def __init__(self, config: ProjectConfig, root: Path) -> None:
        super().__init__()
        self.config = config
        self.arxiv = ArxivDataModule(config, root)

    @property
    def vocabulary(self) -> dict[str, int]:
        return self.arxiv.vocabulary

    def setup(self, stage: str | None = None) -> None:
        self.arxiv.setup(stage)

    def _loader(self, split: str, *, train: bool) -> DataLoader[ViewBatch]:
        cfg, seed = self.config.pretrain, self.config.training.seed
        workers = self.config.training.num_workers
        base = self.arxiv.datasets[split]
        return DataLoader(
            ContrastiveViewDataset(base, cfg, None if train else seed),  # type: ignore[arg-type]
            batch_size=cfg.batch_size,
            shuffle=train,
            drop_last=train and len(base) >= cfg.batch_size,
            num_workers=workers,
            collate_fn=collate_views,
            worker_init_fn=seed_worker if workers else None,
            generator=torch.Generator().manual_seed(seed),
            persistent_workers=workers > 0,
        )

    def train_dataloader(self) -> DataLoader[ViewBatch]:
        return self._loader("train", train=True)

    def val_dataloader(self) -> DataLoader[ViewBatch]:
        return self._loader("val", train=False)


class ContrastiveModule(pl.LightningModule):
    def __init__(
        self,
        config: ProjectConfig,
        *,
        vocabulary: Mapping[str, int],
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.vocabulary = dict(vocabulary)
        self.provenance = dict(provenance or {})
        self.encoder = build_encoder(config.model, len(self.vocabulary))
        self.loss_fn = ContrastiveLoss(config.experiment, config.pretrain.temperature)

    def _step(self, batch: ViewBatch, prefix: str) -> Tensor:
        e1 = self.encoder(batch["token_ids1"], batch["mask1"])
        e2 = self.encoder(batch["token_ids2"], batch["mask2"])
        out = self.loss_fn.compute(e1, e2)
        size = e1.size(0)
        train = prefix == "train"
        self.log(
            f"{prefix}/loss",
            out.total,
            prog_bar=True,
            batch_size=size,
            on_step=train,
            on_epoch=not train,
        )
        for name, value in out.components.items():
            self.log(
                f"{prefix}/{name}",
                value,
                batch_size=size,
                on_step=False,
                on_epoch=True,
            )
        return out.total

    def training_step(self, batch: ViewBatch, batch_idx: int) -> Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: ViewBatch, batch_idx: int) -> None:
        self._step(batch, "val")

    def configure_optimizers(self) -> torch.optim.Optimizer:
        p = self.config.pretrain
        return torch.optim.AdamW(self.parameters(), lr=p.learning_rate, weight_decay=p.weight_decay)

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint[CHECKPOINT_KEY] = {
            "stage": STAGE,
            "config": self.config.to_dict(),
            "vocabulary": self.vocabulary,
            "provenance": self.provenance,
            "rng_state": capture_rng_state(),
        }

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        rng_state = checkpoint.get(CHECKPOINT_KEY, {}).get("rng_state")
        if rng_state is not None:
            restore_rng_state(rng_state)


def find_latest_pretrain_checkpoint(root: Path, config: ProjectConfig) -> Path:
    """Best checkpoint of the newest pre-training run of this experiment."""
    runs = root / config.training.output_dir / pretrain_run_name(config.experiment.name)
    summaries = sorted(runs.glob("*/results/fit_summary.json")) if runs.exists() else []
    if not summaries:
        raise FileNotFoundError(
            f"No pre-training run for {config.experiment.name!r} under {runs}; "
            "run `make pretrain` first or pass an explicit path"
        )
    summary = json.loads(summaries[-1].read_text(encoding="utf-8"))
    return Path(summaries[-1].parents[1] / summary["best_checkpoint"])


def load_pretrained_encoder_state(
    path: Path, config: ProjectConfig, vocabulary: Mapping[str, int]
) -> dict[str, Tensor]:
    """Encoder weights from a pre-training checkpoint, after checking they fit this run.

    Checkpoints are pickles; only load files produced by your own pre-training runs.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Pre-training checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    meta = ckpt.get(CHECKPOINT_KEY)
    if not meta or meta.get("stage") != STAGE:
        raise ValueError(f"{path} is not a pre-training checkpoint (stage={STAGE!r} expected)")
    if not section_matches(meta["config"]["model"], config.to_dict()["model"], ModelConfig):
        raise ValueError("Pre-trained encoder was built with a different model config")
    if meta["vocabulary"] != dict(vocabulary):
        raise ValueError(
            "Pre-training vocabulary differs from the processed one; "
            "re-run preprocessing, pre-training and fine-tuning together"
        )
    if (
        tuple(meta["config"]["experiment"]["active_dimensions"])
        != config.experiment.active_dimensions
    ):
        logger.warning(
            "Pre-trained with widths %s but fine-tuning widths %s",
            meta["config"]["experiment"]["active_dimensions"],
            config.experiment.active_dimensions,
        )
    return {
        k.removeprefix("encoder."): v
        for k, v in ckpt["state_dict"].items()
        if k.startswith("encoder.")
    }


class Pretrainer:
    """Stage 1: contrastive pre-training. Mirrors `Trainer.fit` for artifacts and logging."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self._trainer = Trainer(config)

    def fit(self, root: Path) -> Path:
        cfg, train, pre = self.config, self.config.training, self.config.pretrain
        data = ContrastiveDataModule(cfg, root)
        data.setup("fit")  # validates inputs before any run directory exists
        if len(data.arxiv.datasets["train"]) < 2:
            raise ValueError("Contrastive pre-training needs at least 2 training papers")

        mps = train.device == "mps"
        seed_everything(train.seed, deterministic=train.deterministic, warn_only=mps)
        run = create_run(
            root / train.output_dir,
            pretrain_run_name(cfg.experiment.name),
            {**cfg.to_dict(), "stage": STAGE},
        )
        module = ContrastiveModule(
            cfg,
            vocabulary=data.vocabulary,
            provenance=self._trainer._provenance(data.arxiv, root),
        )
        checkpoint = ModelCheckpoint(
            dirpath=run / "checkpoints",
            filename="best-epoch{epoch:03d}",
            auto_insert_metric_name=False,
            monitor="val/loss",
            mode="min",
            save_top_k=1,
            save_last=True,
        )
        loggers = self._trainer._loggers(run, root)
        flat: dict[str, Any] = {}
        _flatten("", {**cfg.to_dict(), "stage": STAGE}, flat)
        for lg in loggers:
            lg.log_hyperparams(flat)

        steps = max(1, len(data.train_dataloader()))
        trainer = pl.Trainer(
            max_epochs=pre.epochs,
            accelerator=_ACCELERATORS[train.device],
            devices=1,
            deterministic=("warn" if mps else train.deterministic),
            gradient_clip_val=train.grad_clip_norm,
            gradient_clip_algorithm="norm",
            default_root_dir=run,
            logger=loggers,
            callbacks=[checkpoint, LearningRateMonitor(logging_interval="epoch")],
            log_every_n_steps=min(10, steps),
            enable_progress_bar=True,
        )
        logger.info("Pre-training run directory: %s (monitor=val/loss)", run)
        trainer.fit(module, datamodule=data)

        best = checkpoint.best_model_path
        if not best:
            raise RuntimeError("No pre-training checkpoint was saved")
        score = checkpoint.best_model_score
        summary = {
            "experiment": cfg.experiment.name,
            "stage": STAGE,
            "monitor": "val/loss",
            "best_score": None if score is None else float(score),
            "best_checkpoint": str(Path(best).relative_to(run)),
            "last_checkpoint": str(Path(checkpoint.last_model_path).relative_to(run)),
            "epochs_run": trainer.current_epoch,
            "provenance": module.provenance,
        }
        (run / "results" / "fit_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        logger.info("Best val/loss=%s -> %s", summary["best_score"], best)
        return Path(best)
