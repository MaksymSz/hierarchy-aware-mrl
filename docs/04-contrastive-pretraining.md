# Contrastive Pre-training and Supervised Fine-tuning

This document describes how the encoder is trained in two stages: **self-supervised
contrastive pre-training** on unlabeled paper text, followed by **supervised
fine-tuning** with the hierarchy-aware classification loss. It complements
`02-architecture-and-benchmark.md` (model, loss, evaluation grid) and
`03-pipeline-implementation-plan.md` (data pipeline).

---

## 1. Overview

```mermaid
flowchart LR
    Tensors["Tensor cache<br/>(train / val token IDs)"] --> Views["Two augmented views<br/>per paper"]
    Views --> Pre["Stage 1: pretrain<br/>InfoNCE on every MRL prefix<br/>(no labels)"]
    Pre --> CkptPre["outputs/pretrain-&lt;exp&gt;/&lt;run&gt;/<br/>checkpoints/best-*.ckpt"]
    CkptPre -->|"--init-from"| Fine["Stage 2: train<br/>fresh heads, then unfreeze encoder<br/>CE + hierarchy loss"]
    Tensors --> Fine
    Fine --> CkptFine["outputs/&lt;exp&gt;/&lt;run&gt;/<br/>checkpoints/best-*.ckpt"]
    CkptFine --> Eval["evaluate<br/>classification, retrieval,<br/>clustering"]
```

| | Stage 1: `pretrain` | Stage 2: `train --init-from` |
|---|---|---|
| Objective | Symmetric InfoNCE between two views of the same paper | Class-weighted cross-entropy per level (+ KL hierarchy term) |
| Labels | **Never read** | Group / archive / category |
| Data | Train split (fit) and validation split (model selection) | Same |
| Trained parts | Encoder only | Heads, then heads + encoder |
| Model selection | Lowest `val/loss` | Highest `val/<checkpoint_metric>` (mean over widths) |
| Output dir | `outputs/pretrain-<experiment>/<run>/` | `outputs/<experiment>/<run>/` |

All four experiments (`baseline`, `mrl`, `hierarchical`, `hierarchy_mrl`) pre-train
the same way. The taxonomy and labels enter only in stage 2, so differences between
experiments after fine-tuning are attributable to the supervised objective and not
to hierarchy information leaking into pre-training. Pre-training is run per
experiment because the experiment decides the active prefix widths (`baseline` and
`hierarchical`: 512 only; `mrl` and `hierarchy_mrl`: 32/64/128/256/512).

---

## 2. Stage 1: contrastive pre-training

### 2.1 Inputs

Pre-training reads the same on-disk tensor cache as supervised training
(`data/processed/tensors/{train,val}/<idx>.pt`) and uses only `token_ids`. Labels,
masks and POS vectors in the cache are ignored. The test split is never touched.
The vocabulary is the train-fitted `vocabulary.txt`.

### 2.2 Views and augmentations

Each access of a training paper draws two fresh views. A view is built in this order
(`training/pretrain.py`):

1. **Crop.** `crop_pair` cuts two contiguous spans whose lengths are drawn uniformly
   from `crop_min_ratio`–`crop_max_ratio` of the paper's tokens.
   - With probability `disjoint_prob` the spans are **non-overlapping** (lengths are
     shrunk proportionally if they would not fit). Matching two disjoint parts of an
     abstract cannot be done by lexical overlap, so the encoder has to capture topic.
   - Otherwise the two spans are drawn independently and may overlap.
2. **Local shuffle** (`perturb_tokens`). Tokens are permuted inside consecutive
   windows of `shuffle_window` tokens, which weakens exact n-gram matching while
   keeping coarse order.
3. **Mask.** Each token is replaced by `<unk>` (id 1) with probability `token_mask`.
4. **Delete.** Each token is dropped with probability `token_dropout`. At least one
   token always survives.

On top of this, the encoder's own dropout is active in training mode, so the two
views also differ in the SimCSE sense. Validation views are generated from a
generator seeded by `(training.seed, index)`, so `val/loss` is comparable across
epochs; training views are re-drawn on every access.

The cache stores the concatenated title and abstract with no boundary marker, so
title-versus-abstract views are not available without changing preprocessing.

### 2.3 Loss

Let `e1, e2 ∈ R^{B×512}` be the encoder outputs for the two views of a batch. For
each active width `d` the prefixes are L2-normalized, `z_i^{(d)} = normalize(e_i[:, :d])`,
and

```
S^{(d)} = z_1^{(d)} (z_2^{(d)})^T / τ
L_d     = ½ ( CE(S^{(d)}, arange(B)) + CE(S^{(d)T}, arange(B)) )
L       = Σ_d w_d L_d / Σ_d w_d
```

Row `i` of the other view is the positive; the other `B-1` rows are negatives
(in-batch negatives, no memory bank). `w_d` are the experiment's `dimension_weights`.
This is the same Matryoshka construction used in supervised training: every nested
prefix must be independently useful. The implementation is `info_nce` and
`ContrastiveLoss` in `training/losses.py`.

Logged per epoch: `train/loss`, `val/loss`, per-width `d{dim}/loss`, and
`pair_acc` (the fraction of papers whose positive view is the top match in the
batch). `pair_acc` is a diagnostic of how easy the pretext task is.

### 2.4 Configuration (`configs/pretrain.yaml`)

| Key | Default | Meaning |
|---|---|---|
| `epochs` | 30 | Pre-training epochs |
| `batch_size` | 256 | Papers per batch; also the number of negatives + 1 |
| `learning_rate`, `weight_decay` | 1e-3, 1e-4 | AdamW |
| `temperature` | 0.1 | InfoNCE temperature τ |
| `crop_min_ratio`, `crop_max_ratio` | 0.3, 0.8 | Range of the crop length as a fraction of the paper |
| `disjoint_prob` | 0.5 | Probability that a pair uses non-overlapping crops |
| `token_dropout` | 0.15 | Fraction of tokens deleted per view |
| `token_mask` | 0.1 | Fraction of tokens replaced by `<unk>` |
| `shuffle_window` | 3 | Window size of local shuffling (0 or 1 disables) |
| `finetune_freeze_epochs` | 2 | Stage 2: epochs the encoder stays frozen |
| `finetune_encoder_lr_scale` | 0.1 | Stage 2: encoder LR = scale × `training.learning_rate` |

Device, seed, determinism, `num_workers` and `grad_clip_norm` are shared with
`configs/training.yaml`. Validation (`utils/config.py`) rejects non-positive
temperature, `crop_min_ratio > crop_max_ratio`, `token_dropout + token_mask >= 1`,
`batch_size < 2` and similar.

### 2.5 Artifacts

```text
outputs/pretrain-<experiment>/<run_id>/
├── config.yaml              # resolved config + stage: pretrain
├── environment.json
├── checkpoints/
│   ├── best-epoch<NNN>.ckpt # lowest val/loss
│   └── last.ckpt
├── logs/csv/metrics.csv     # also logged to MLflow when installed
└── results/fit_summary.json # best checkpoint, score, epochs, dataset provenance
```

Checkpoint metadata (`checkpoint["arxiv_mrl"]`) holds `stage: "pretrain"`, the
resolved config, the vocabulary, dataset/taxonomy provenance and RNG states.
`state_dict` keys are prefixed `encoder.` (there are no heads).

---

## 3. Stage 2: supervised fine-tuning

`arxiv-mrl train --init-from <ckpt|latest>` builds the usual `PaperClassifier`,
loads the pre-trained weights into its encoder, and leaves the classification heads
at their fresh initialization. Training then proceeds in two phases controlled by
`configs/pretrain.yaml`:

1. **Linear probe** for `finetune_freeze_epochs` epochs. The encoder has
   `requires_grad=False` and is kept in eval mode (no dropout), so only the heads
   move. This stops random head gradients from damaging the pre-trained encoder
   (the LP-FT recipe).
2. **Full fine-tuning.** The encoder is unfrozen and trained with learning rate
   `finetune_encoder_lr_scale × training.learning_rate`; heads keep the base rate.
   Optimizer parameter groups are fixed up front, so unfreezing needs no optimizer
   rebuild.

Everything else (loss, class weights, validation metrics, checkpoint selection,
logging) is identical to training from scratch, so the two are directly comparable.

### 3.1 Safety checks (`load_pretrained_encoder_state`)

The load is refused, before any run directory is created, when:

- the file does not exist or is not a pre-training checkpoint (`stage != "pretrain"`);
- the checkpoint's `model` config differs from the current one;
- the pre-training vocabulary differs from the processed vocabulary (re-run
  preprocessing, pre-training and fine-tuning together).

A mismatch between the pre-training and fine-tuning prefix widths only logs a
warning, since the encoder architecture is the same.

### 3.2 Provenance

The fine-tuned run records `init_from` in `checkpoint["arxiv_mrl"]["provenance"]`,
and `evaluate` copies the provenance into `results/metrics.json`, so every metric
file says whether its encoder was pre-trained and from which checkpoint.

`--init-from latest` resolves to the best checkpoint of the newest run under
`outputs/pretrain-<experiment>/`, using each run's `fit_summary.json`.

---

## 4. Commands

```sh
make pretrain EXPERIMENT=mrl                  # stage 1
make train EXPERIMENT=mrl INIT_FROM=latest    # stage 2 (or INIT_FROM=<checkpoint path>)
make train EXPERIMENT=mrl                     # from scratch, for comparison
make evaluate EXPERIMENT=mrl                  # newest train run (pre-trained or not)
```

Direct equivalents: `uv run arxiv-mrl pretrain --experiment mrl` and
`uv run arxiv-mrl train --experiment mrl --init-from latest`.

A full ablation per experiment is: `pretrain` → `train INIT_FROM=latest` →
`evaluate`, and `train` (scratch) → `evaluate`, then compare the two `metrics.json`
files. Note that `evaluate` always picks the newest run under `outputs/<experiment>/`;
pass `--checkpoint` to evaluate the other one.

---

## 5. Implementation map

| Piece | Location |
|---|---|
| Augmentations: `crop_pair`, `perturb_tokens`, `make_views` | `src/arxiv_mrl/training/pretrain.py` |
| View dataset and collate: `ContrastiveViewDataset`, `collate_views` | same |
| Data module: `ContrastiveDataModule` (wraps `ArxivDataModule`) | same |
| Lightning module: `ContrastiveModule` (encoder only) | same |
| Stage driver: `Pretrainer.fit` | same |
| Hand-off: `load_pretrained_encoder_state`, `find_latest_pretrain_checkpoint` | same |
| InfoNCE: `info_nce`, `ContrastiveLoss` | `src/arxiv_mrl/training/losses.py` |
| Freeze / LR scale / parameter groups | `PaperLightningModule` in `training/module.py` |
| `Trainer.fit(root, init_from=...)` | `src/arxiv_mrl/training/trainer.py` |
| Config: `PretrainConfig`, validation | `src/arxiv_mrl/utils/config.py`, `configs/pretrain.yaml` |
| CLI: `pretrain`, `train --init-from` | `src/arxiv_mrl/cli.py`, `Makefile` |
| Tests | `tests/test_pretrain.py` |

### Tests (`tests/test_pretrain.py`)

- Crops are contiguous and respect the ratio bounds; disjoint crops never overlap
  and always fit, including for 2- and 3-token papers; independent crops can overlap.
- Mask and delete rates match their settings; local shuffle never crosses a window;
  every view keeps at least one token; views are reproducible from a seed.
- The default recipe produces markedly lower token overlap between the two views
  than a light crop-and-dropout recipe.
- InfoNCE prefers aligned views; `ContrastiveLoss` covers every width and
  normalizes the width weights; batches under 2 papers are rejected.
- Collation pads both views with correct masks; validation views are seeded and
  training views are not.
- End to end on a synthetic cache: pre-train, fine-tune with the encoder frozen for
  the whole run (encoder weights stay bit-identical), fine-tune unfrozen (weights
  change), evaluate (provenance carries `init_from`).
- Rejection of wrong-stage checkpoints, vocabulary or model-config mismatches,
  missing files (no run directory created), and invalid pre-training config.

---

## 6. Design decisions and known limitations

- **Self-supervised, not SupCon.** Positives are two views of the same paper, so
  stage 1 is genuine pre-training that needs no labels. A supervised-contrastive
  variant (same category as positive) would give stronger clusters but is a second
  supervised loss rather than pre-training; it is not implemented.
- **Hierarchy only in stage 2.** Taxonomy-weighted positives were considered and
  rejected to keep the pre-training comparable across all four experiments.
- **First recipe was too easy.** The first version used a single crop of at least
  60% of the tokens plus 10% token dropout. On the real data (2,282 training papers)
  the training InfoNCE fell to about 0.3 and `pair_acc` reached about 1.0 within a
  few epochs: two heavily overlapping crops of a paper are trivially matched among
  256 others, which gives little incentive to learn topical structure. The recipe in
  section 2.2 (smaller and variable crops, non-overlapping pairs, masking, local
  shuffling) was introduced to make the pretext task harder; see section 7 for the
  measured effect.
- **In-batch negatives may be false negatives.** Two different papers on the same
  topic are treated as negatives. With batches of 256 over many categories this is
  a mild effect, but it limits how tight same-category clusters can become.
- **Speed.** Each step encodes two views with a BiGRU, so one epoch costs roughly
  twice a supervised epoch (about 2 minutes on MPS at 2,282 papers), and 30 epochs
  takes about an hour. Lower `pretrain.epochs` for quick checks.
- **MPS determinism.** As for supervised training, `deterministic: true` on MPS only
  warns because some kernels have no deterministic implementation.
- **No pre-training-only evaluation yet.** `evaluate` needs classification heads,
  so a pre-trained encoder is judged through fine-tuning. A head-free evaluation of
  raw embeddings (retrieval and clustering straight after stage 1) would reuse the
  existing metrics and is a natural next step.
- **Checkpoints are pickles.** Load only checkpoints produced by your own runs.

---

## 7. Measured effect of the stronger augmentations

A 3-epoch pre-training of the `mrl` experiment with the default recipe on the real
processed data (2,282 train / 421 val papers, batch size 256, MPS), using a scratch
copy of the configs:

| Epoch | train `pair_acc` | val `pair_acc` (mean over widths) | val `pair_acc` d=32 | val `pair_acc` d=512 | val `loss` |
|---|---|---|---|---|---|
| 0 | 0.42 | 0.50 | 0.41 | 0.55 | 3.04 |
| 1 | 0.46 | 0.51 | 0.42 | 0.56 | 2.97 |
| 2 | 0.49 | 0.52 | 0.43 | 0.57 | 2.91 |

With the first recipe, `pair_acc` was about 1.0 and the training loss about 0.3 at
epoch 13 of an interrupted 30-epoch run. The pretext task is now far from saturated
and `val/loss` is still falling, so there is room to learn.

Caveats on this comparison:

- It is not like for like: the earlier figures are training-set values around epoch
  13, the new ones are after only 3 epochs. The earlier run was stopped before it
  produced validation numbers, and it is not known how much of the difference comes
  from the recipe and how much from training length.
- The 3-epoch run is a check of task difficulty only. Whether the harder recipe
  yields a better fine-tuned encoder has **not** been measured yet; that needs the
  full ablation of section 4 (pre-trained vs. scratch, same experiment, same data).
- Small validation set: the second validation batch holds only 165 papers, so its
  `pair_acc` is slightly optimistic compared with a full 256-paper batch.
