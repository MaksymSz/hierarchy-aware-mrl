"""PyTorch Lightning training with explicit config, manifests and artifacts."""

import importlib.util
import json
import logging
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, Logger, MLFlowLogger

from arxiv_mrl.data.fingerprint import fingerprint, get_git_sha
from arxiv_mrl.training.datamodule import ArxivDataModule
from arxiv_mrl.training.module import PaperLightningModule
from arxiv_mrl.utils.config import ProjectConfig
from arxiv_mrl.utils.experiment import create_run
from arxiv_mrl.utils.reproducibility import seed_everything
from arxiv_mrl.utils.tracking import config_files, provenance_tags

logger = logging.getLogger(__name__)

_ACCELERATORS = {"cpu": "cpu", "cuda": "gpu", "mps": "mps"}


def _flatten(prefix: str, value: Any, out: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _flatten(f"{prefix}.{key}" if prefix else str(key), item, out)
    else:
        out[prefix] = str(value) if isinstance(value, (tuple, list)) else value


class Trainer:
    def __init__(self, config: ProjectConfig) -> None:
        self.config = config

    def _provenance(self, data: ArxivDataModule, root: Path) -> dict[str, Any]:
        paths = data.paths
        taxonomy_raw = json.loads(paths.taxonomy.read_text(encoding="utf-8"))
        return {
            "dataset_fingerprint": fingerprint(
                [paths.manifest, paths.vocabulary, paths.label_maps, paths.taxonomy],
                self.config.data,
            ),
            "taxonomy_source": taxonomy_raw.get("source"),
            "taxonomy_version": taxonomy_raw.get("version"),
            "git_sha": get_git_sha(root),
            "split_sizes": {s: len(d) for s, d in data.datasets.items()},
        }

    def _loggers(self, run: Path, root: Path) -> list[Logger]:
        loggers: list[Logger] = [CSVLogger(save_dir=run / "logs", name="csv", version="")]
        if importlib.util.find_spec("mlflow") is not None:
            tracking_dir = root / self.config.training.output_dir / "mlruns"
            loggers.append(
                MLFlowLogger(
                    experiment_name="arxiv-mrl",
                    run_name=f"{self.config.experiment.name}-{run.name}",
                    tracking_uri=tracking_dir.resolve().as_uri(),
                )
            )
        else:
            logger.info("MLflow not installed; logging to CSV only (`uv sync --group tracking`)")
        return loggers

    def _log_run_metadata(self, lg: MLFlowLogger, root: Path, provenance: dict[str, Any]) -> None:
        """Tag the MLflow run with git/dataset provenance and attach the config YAMLs."""
        client, run_id = lg.experiment, lg.run_id
        tags = {"stage": "train", "experiment": self.config.experiment.name}
        tags.update(provenance_tags(root, provenance))
        for key, value in tags.items():
            client.set_tag(run_id, key, value)
        for path in config_files(root, self.config.experiment.name):
            client.log_artifact(run_id, str(path), "configs")

    def fit(self, root: Path, init_from: Path | None = None) -> Path:
        """Return best checkpoint path; only initialize a run after inputs validate.

        Checkpoints include model/optimizer state, epoch, RNG states, resolved config,
        vocabulary/label maps and dataset/taxonomy provenance.

        With ``init_from`` (a pre-training checkpoint) the encoder starts from those
        weights and the heads are fresh: the encoder stays frozen for
        ``pretrain.finetune_freeze_epochs`` epochs, then trains at
        ``pretrain.finetune_encoder_lr_scale`` times the base learning rate.
        """
        cfg, train = self.config, self.config.training
        data = ArxivDataModule(cfg, root)
        data.setup("fit")  # validates inputs before any run directory is created
        assert data.taxonomy is not None

        # MPS lacks deterministic kernels for some ops (e.g. embedding backward): warn, don't abort.
        mps = train.device == "mps"
        provenance = self._provenance(data, root)
        finetune: dict[str, Any] = {}
        encoder_state = None
        if init_from is not None:
            from arxiv_mrl.training.pretrain import load_pretrained_encoder_state

            encoder_state = load_pretrained_encoder_state(init_from, cfg, data.vocabulary)
            provenance["init_from"] = str(init_from)
            finetune = {
                "encoder_lr_scale": cfg.pretrain.finetune_encoder_lr_scale,
                "freeze_encoder_epochs": cfg.pretrain.finetune_freeze_epochs,
            }
        seed_everything(train.seed, deterministic=train.deterministic, warn_only=mps)
        run = create_run(root / train.output_dir, cfg.experiment.name, cfg.to_dict())
        module = PaperLightningModule(
            cfg,
            vocabulary=data.vocabulary,
            label_maps=data.label_maps,
            taxonomy=data.taxonomy,
            class_weights=data.class_weights,
            provenance=provenance,
            **finetune,
        )
        encoder = module.model.encoder
        if encoder_state is not None:
            encoder.load_state_dict(encoder_state)
            assert init_from is not None
            logger.info(
                "Pre-trained backbone: %s (%d params) initialized from %s; heads are fresh, "
                "encoder frozen for %d epoch(s) then trained at %.3gx the base learning rate",
                type(encoder).__name__,
                sum(p.numel() for p in encoder.parameters()),
                init_from,
                finetune["freeze_encoder_epochs"],
                finetune["encoder_lr_scale"],
            )
        else:
            logger.info(
                "Pre-trained backbone: none; %s trained from scratch (pass --init-from to "
                "start from a contrastive pre-training checkpoint)",
                type(encoder).__name__,
            )

        monitor = f"val/{train.checkpoint_metric}"
        checkpoint = ModelCheckpoint(
            dirpath=run / "checkpoints",
            filename="best-epoch{epoch:03d}",
            auto_insert_metric_name=False,
            monitor=monitor,
            mode="max",
            save_top_k=1,
            save_last=True,
        )
        loggers = self._loggers(run, root)
        flat: dict[str, Any] = {}
        _flatten("", cfg.to_dict(), flat)
        for lg in loggers:
            lg.log_hyperparams(flat)
            if isinstance(lg, MLFlowLogger):
                self._log_run_metadata(lg, root, module.provenance)

        steps_per_epoch = max(1, len(data.train_dataloader()))
        trainer = pl.Trainer(
            max_epochs=train.epochs,
            accelerator=_ACCELERATORS[train.device],
            devices=1,
            deterministic=("warn" if mps else train.deterministic),
            gradient_clip_val=train.grad_clip_norm,
            gradient_clip_algorithm="norm",
            default_root_dir=run,
            logger=loggers,
            callbacks=[checkpoint, LearningRateMonitor(logging_interval="epoch")],
            log_every_n_steps=min(10, steps_per_epoch),
            enable_progress_bar=True,
        )
        logger.info("Run directory: %s (monitor=%s)", run, monitor)
        trainer.fit(module, datamodule=data)

        best = checkpoint.best_model_path
        if not best:
            raise RuntimeError(f"No checkpoint was saved; is {monitor!r} being logged?")
        score = checkpoint.best_model_score
        summary = {
            "experiment": cfg.experiment.name,
            "monitor": monitor,
            "best_score": None if score is None else float(score),
            "best_checkpoint": str(Path(best).relative_to(run)),
            "last_checkpoint": str(Path(checkpoint.last_model_path).relative_to(run)),
            "epochs_run": trainer.current_epoch,
            "provenance": module.provenance,
        }
        (run / "results" / "fit_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        logger.info("Best %s=%s -> %s", monitor, summary["best_score"], best)
        return Path(best)
