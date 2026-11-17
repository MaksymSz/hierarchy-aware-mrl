"""LightningModule: PaperClassifier + hierarchy-aware loss, per-prefix validation metrics."""

import logging
from collections import defaultdict
from collections.abc import Mapping
from typing import Any

import pytorch_lightning as pl
import torch
from torch import Tensor

from arxiv_mrl.data.dataset import PaperBatch
from arxiv_mrl.data.taxonomy import Taxonomy
from arxiv_mrl.evaluation.metrics import (
    category_to_group_ids,
    classification_metrics,
    collapsed_group_accuracy,
    confusion_matrix,
    confusion_matrix_figure,
    hierarchical_consistency,
    predicted_paths,
)
from arxiv_mrl.models.classification_heads import ClassificationHeads
from arxiv_mrl.models.encoder import build_encoder
from arxiv_mrl.models.mrl import PaperClassifier
from arxiv_mrl.training.losses import ClassificationLoss
from arxiv_mrl.training.schedule import lr_multiplier
from arxiv_mrl.utils.config import ProjectConfig
from arxiv_mrl.utils.reproducibility import capture_rng_state, restore_rng_state

logger = logging.getLogger(__name__)

CHECKPOINT_KEY = "arxiv_mrl"


def build_classifier(
    config: ProjectConfig, vocab_size: int, class_counts: Mapping[str, int]
) -> PaperClassifier:
    dims = config.experiment.active_dimensions
    return PaperClassifier(
        build_encoder(config.model, vocab_size),
        ClassificationHeads(dims, class_counts),
        dims,
    )


class PaperLightningModule(pl.LightningModule):
    def __init__(
        self,
        config: ProjectConfig,
        *,
        vocabulary: Mapping[str, int],
        label_maps: Mapping[str, Mapping[str, int]],
        taxonomy: Taxonomy,
        class_weights: Mapping[str, Tensor] | None = None,
        provenance: Mapping[str, Any] | None = None,
        encoder_lr_scale: float = 1.0,
        freeze_encoder_epochs: int = 0,
    ) -> None:
        super().__init__()
        exp = config.experiment
        if config.training.checkpoint_metric == "hierarchical_consistency" and not (
            exp.hierarchy_aware
        ):
            raise ValueError("hierarchical_consistency needs a hierarchy-aware experiment")
        self.config = config
        self.vocabulary = dict(vocabulary)
        self.label_maps = {level: dict(m) for level, m in label_maps.items()}
        self.taxonomy = taxonomy
        self.provenance = dict(provenance or {})
        self.encoder_lr_scale = encoder_lr_scale
        self.freeze_encoder_epochs = freeze_encoder_epochs
        self.id_to_label = {
            level: {i: name for name, i in m.items()} for level, m in self.label_maps.items()
        }
        class_counts = {level: len(self.label_maps[level]) for level in exp.head_levels}
        self.model = build_classifier(config, len(self.vocabulary), class_counts)
        self.loss_fn = ClassificationLoss(
            exp, taxonomy, label_maps=self.label_maps, class_weights=class_weights
        )
        self.category_to_group = category_to_group_ids(self.label_maps, taxonomy)
        self._val_outputs: dict[int, dict[str, list[Tensor]]] = {}

    def forward(self, token_ids: Tensor, attention_mask: Tensor) -> Any:
        return self.model(token_ids, attention_mask)

    def on_train_epoch_start(self) -> None:
        """Linear-probe phase: keep the pre-trained encoder frozen (and dropout-free)."""
        frozen = self.current_epoch < self.freeze_encoder_epochs
        self.model.encoder.requires_grad_(not frozen)
        if frozen:
            self.model.encoder.eval()

    def training_step(self, batch: PaperBatch, batch_idx: int) -> Tensor:
        out = self.loss_fn.compute(self.model(batch["token_ids"], batch["attention_mask"]), batch)
        size = batch["token_ids"].size(0)
        self.log("train/loss", out.total, prog_bar=True, batch_size=size)
        for name, value in out.components.items():
            self.log(f"train/{name}", value, batch_size=size)
        return out.total

    def on_validation_epoch_start(self) -> None:
        self._val_outputs = defaultdict(lambda: defaultdict(list))

    def validation_step(self, batch: PaperBatch, batch_idx: int) -> None:
        logits = self.model(batch["token_ids"], batch["attention_mask"])
        out = self.loss_fn.compute(logits, batch)
        self.log(
            "val/loss",
            out.total,
            prog_bar=True,
            batch_size=batch["token_ids"].size(0),
            on_step=False,
            on_epoch=True,
        )
        for dim, per_level in logits.items():
            store = self._val_outputs[dim]
            for level, level_logits in per_level.items():
                store[f"pred_{level}"].append(level_logits.argmax(dim=-1).cpu())
                store[f"target_{level}"].append(batch["targets"][level].cpu())
                store[f"mask_{level}"].append(batch["target_mask"][level].cpu())

    def _cat(self, store: Mapping[str, list[Tensor]], key: str) -> Tensor:
        return torch.cat(store[key])

    def on_validation_epoch_end(self) -> None:
        exp = self.config.experiment
        metrics_by_dim: dict[int, dict[str, float]] = {}
        for dim, store in self._val_outputs.items():
            valid = self._cat(store, "mask_category").bool()
            if not bool(valid.any()):
                raise ValueError("Validation split has no samples with a category label")
            result = classification_metrics(
                self._cat(store, "pred_category")[valid],
                self._cat(store, "target_category")[valid],
                num_classes=len(self.label_maps["category"]),
            )
            metrics = {k: result[k] for k in ("accuracy", "macro_f1", "micro_f1")}
            metrics["collapsed_group_accuracy"] = collapsed_group_accuracy(
                self._cat(store, "pred_category")[valid],
                self._cat(store, "target_category")[valid],
                self.category_to_group,
            )
            if exp.hierarchy_aware:
                paths = predicted_paths(
                    self._cat(store, "pred_group").tolist(),
                    self._cat(store, "pred_archive").tolist(),
                    self._cat(store, "pred_category").tolist(),
                    self.id_to_label,
                    self.taxonomy,
                )
                metrics["hierarchical_consistency"] = hierarchical_consistency(paths, self.taxonomy)
                group_valid = self._cat(store, "mask_group").bool()
                if bool(group_valid.any()):
                    group_hits = self._cat(store, "pred_group") == self._cat(store, "target_group")
                    metrics["group_accuracy"] = float(group_hits[group_valid].float().mean())
            metrics_by_dim[dim] = metrics
            self.log_dict({f"val/d{dim}/{name}": value for name, value in metrics.items()})
        for name in next(iter(metrics_by_dim.values())):
            mean = sum(m[name] for m in metrics_by_dim.values()) / len(metrics_by_dim)
            self.log(f"val/{name}", mean, prog_bar=name == self.config.training.checkpoint_metric)
        self._log_confusion_matrix()
        self._val_outputs = {}

    def _log_confusion_matrix(self) -> None:
        """Category confusion matrix at the widest prefix, for loggers that take figures."""
        if self.trainer.sanity_checking or not self._val_outputs:
            return
        loggers: list[Any] = [
            lg
            for lg in self.loggers
            if hasattr(getattr(lg, "experiment", None), "add_figure")
            or lg.__class__.__name__ == "MLFlowLogger"
        ]
        if not loggers:
            return
        store = self._val_outputs[max(self._val_outputs)]
        valid = self._cat(store, "mask_category").bool()
        labels = [self.id_to_label["category"][i] for i in range(len(self.label_maps["category"]))]
        matrix = confusion_matrix(
            self._cat(store, "pred_category")[valid],
            self._cat(store, "target_category")[valid],
            num_classes=len(labels),
        )
        figure = confusion_matrix_figure(matrix, labels)
        for lg in loggers:
            if hasattr(lg.experiment, "add_figure"):
                lg.experiment.add_figure("val/confusion_matrix", figure, self.current_epoch)
            else:
                lg.experiment.log_figure(
                    lg.run_id, figure, f"confusion_matrix/epoch{self.current_epoch}.png"
                )

    def configure_optimizers(self) -> Any:
        t = self.config.training
        groups = [
            {
                "params": list(self.model.encoder.parameters()),
                "lr": t.learning_rate * self.encoder_lr_scale,
            },
            {"params": list(self.model.heads.parameters()), "lr": t.learning_rate},
        ]
        optimizer = torch.optim.AdamW(groups, weight_decay=t.weight_decay)
        if t.lr_schedule == "constant" and t.warmup_ratio == 0.0:
            return optimizer
        total = int(self.trainer.estimated_stepping_batches)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: lr_multiplier(step, total, t.warmup_ratio, t.lr_schedule)
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint[CHECKPOINT_KEY] = {
            "config": self.config.to_dict(),
            "vocabulary": self.vocabulary,
            "label_maps": self.label_maps,
            "provenance": self.provenance,
            "rng_state": capture_rng_state(),
        }

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        rng_state = checkpoint.get(CHECKPOINT_KEY, {}).get("rng_state")
        if rng_state is not None:
            restore_rng_state(rng_state)
