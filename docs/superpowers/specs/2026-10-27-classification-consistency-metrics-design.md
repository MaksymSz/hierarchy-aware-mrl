# Issue 3.1: Classification and consistency metrics on torchmetrics

## Goal

`classification_metrics()` and `hierarchical_consistency()` (`evaluation/metrics.py`) are computed
with `torchmetrics`, add a category-to-group collapse and a confusion matrix, warn instead of
silently zeroing, and are logged through `self.log_dict` in `PaperLightningModule`.

## Starting point

Both functions already exist, hand-rolled in torch, and are called by `PaperLightningModule`
(validation) and `evaluation/scoring.py`. Missing: torchmetrics, confusion matrix, group collapse
from category predictions, warnings, sklearn parity tests, `log_dict`. The module in this repo is
`PaperLightningModule` (the issue's `PaperClassifierLightning`).

## Decisions

- Macro-F1 averages over classes with support in the targets (unchanged numbers). Computed as
  `MulticlassF1Score(average=None)` masked by support. sklearn equivalent: `labels=<supported>`.
- Zero-division/support are logged with `logging` warnings: classes predicted but without support,
  and supported classes with no true positives (F1 = 0 by convention).
- `classification_metrics` keeps its signature and return keys.
- Group collapse: `category_to_group_ids(label_maps, taxonomy)` maps each category ID to the group
  ID of `taxonomy.path(category)[0]`; `collapsed_group_accuracy(...)` accuracy after collapsing
  both predictions and targets. Logged as `collapsed_group_accuracy` for every model, alongside the
  existing head-based `group_accuracy` (hierarchy-aware models only). Both are kept.
- `confusion_matrix()` wraps `MulticlassConfusionMatrix`; `confusion_matrix_figure()` renders it
  (matplotlib imported lazily). The module logs the category figure at the widest width to loggers
  that expose `add_figure` (TensorBoard) or an MLflow `log_figure`; otherwise nothing.
- `hierarchical_consistency` logic is unchanged (independent per-head paths, before constrained
  decoding); it gains tests only.
- Validation logs one `self.log_dict` call per width with the existing `val/d{dim}/{name}` keys.
- `torchmetrics` is declared in `pyproject.toml` (already in the lockfile transitively).

## Tests

- sklearn parity on a controlled fixture (accuracy, micro/macro F1 with `labels=`, confusion
  matrix); skipped if sklearn is absent.
- Consistency 1.0 on all-legal, < 1.0 on mixed paths.
- Warnings asserted with `caplog`; collapsed group accuracy on a hand-computed fixture.
- One-epoch Lightning fit asserts `val/d*/collapsed_group_accuracy` is logged.
