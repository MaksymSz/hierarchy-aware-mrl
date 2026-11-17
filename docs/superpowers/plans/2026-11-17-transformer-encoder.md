# Transformer Encoder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a from-scratch RoPE/RMSNorm/SwiGLU Transformer encoder selectable via config, keeping the BiGRU encoder as the comparison baseline.

**Architecture:** `Encoder` base class, `BiGRUAttentionEncoder` (unchanged weights/behaviour) and a new `TransformerEncoder` share `forward(token_ids, attention_mask) -> [B, embedding_dim]`. A `build_encoder` factory dispatches on `config.model.encoder`; `PaperClassifier`, heads and losses are untouched. A `--model` CLI flag selects `configs/<name>.yaml` (default `model`).

**Tech Stack:** PyTorch 2.14 (`nn.RMSNorm`, `F.scaled_dot_product_attention`), PyTorch Lightning, pytest, uv.

Spec: `docs/superpowers/specs/2026-11-17-transformer-encoder-design.md`

**Spec refinements found while planning** (the code differs from what the spec assumed):
- Checkpoints store the model config and compare it with `!=` (`evaluation/evaluator.py:71`, `training/pretrain.py:299`). Adding config fields would break every existing checkpoint, so Task 1 adds a comparison that fills in defaults for missing keys.
- `load_config` only reads `configs/model.yaml`, so Task 4 adds a `--model` flag and `configs/model_transformer.yaml`.
- `BiGRUAttentionEncoder` keeps its parameter names so existing checkpoints load; the Transformer gets its own pooling module instead of refactoring the BiGRU's.
- Out of scope: the benchmark grid (`benchmark/`) still resolves configs with the default model file. `find_latest_checkpoint` is per experiment, so BiGRU and Transformer runs of one experiment share a folder; a mismatch is caught by the config check with a clear error.

## File structure

- Modify `src/arxiv_mrl/utils/config.py`: new `ModelConfig` fields, validation, `model_section_matches`, `load_config(model=...)`.
- Modify `src/arxiv_mrl/models/encoder.py`: `Encoder` base class, `TransformerEncoder` and its building blocks, `build_encoder`.
- Modify `training/module.py`, `training/pretrain.py`, `evaluation/evaluator.py`, `evaluation/extraction.py`, `models/mrl.py`: use the factory / `Encoder` type; use `model_section_matches`.
- Modify `src/arxiv_mrl/cli.py`: `--model` flag.
- Create `configs/model_transformer.yaml`.
- Modify `tests/test_config.py`, `tests/test_training.py`; create `tests/test_encoder.py`.
- Modify `docs/02-architecture-and-benchmark.md`, `README.md`.

---

### Task 1: Config fields, validation and checkpoint-compatible comparison

**Files:**
- Modify: `src/arxiv_mrl/utils/config.py` (`ModelConfig` ~line 56, `load_config` ~line 220, encoder check ~line 266)
- Create: `configs/model_transformer.yaml`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing tests** (append to `tests/test_config.py`)

```python
import shutil

from arxiv_mrl.utils.config import model_section_matches


def _transformer_root(tmp_path: Path, **overrides: object) -> Path:
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    path = tmp_path / "configs" / "model_transformer.yaml"
    content = yaml.safe_load(path.read_text())
    content.update(overrides)
    path.write_text(yaml.safe_dump(content))
    return tmp_path


def test_transformer_config_loads() -> None:
    config = load_config(ROOT, "baseline", model="model_transformer")
    assert config.model.encoder == "transformer"
    assert config.model.hidden_dim % config.model.num_heads == 0


def test_default_model_is_still_bigru() -> None:
    assert load_config(ROOT, "baseline").model.encoder == "bigru_attention"


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_heads": 3},  # 256 % 3 != 0
        {"num_heads": 256},  # head dim 1 is odd
        {"hidden_dim": 250, "num_heads": 2},  # head dim 125 is odd
        {"ffn_multiplier": 0},
        {"rope_theta": -1.0},
    ],
)
def test_bad_transformer_config_rejected(overrides: dict, tmp_path: Path) -> None:
    root = _transformer_root(tmp_path, **overrides)
    with pytest.raises(ValueError):
        load_config(root, "baseline", model="model_transformer")


def test_unknown_encoder_rejected(tmp_path: Path) -> None:
    root = _transformer_root(tmp_path, encoder="lstm")
    with pytest.raises(ValueError):
        load_config(root, "baseline", model="model_transformer")


def test_model_section_matches_fills_defaults_for_old_checkpoints() -> None:
    current = load_config(ROOT, "baseline").to_dict()["model"]
    old = {k: v for k, v in current.items() if k not in ("num_heads", "ffn_multiplier", "rope_theta")}
    assert model_section_matches(old, current)
    assert not model_section_matches({**old, "hidden_dim": 999}, current)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_config.py -q`
Expected: FAIL (ImportError for `model_section_matches`).

- [ ] **Step 3: Implement**

In `ModelConfig`, after `classifier: str` add:

```python
    num_heads: int = 4
    ffn_multiplier: float = 8 / 3
    rope_theta: float = 10000.0
```

Add below `_has_default`:

```python
def model_section_matches(saved: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    """Compare a checkpoint's stored model config with the current one.

    Fields added after the checkpoint was written are filled with their defaults, so older
    checkpoints stay loadable.
    """
    defaults = {f.name: f.default for f in fields(ModelConfig) if f.default is not MISSING}
    return {**defaults, **dict(saved)} == dict(current)
```

(add `from collections.abc import Mapping` and `Any` to the imports if absent; `fields` and `MISSING` are already used in this file.)

Change the `load_config` signature and model section load:

```python
def load_config(root: Path, experiment: str = "baseline", model: str = "model") -> ProjectConfig:
```
```python
        _section(folder / f"{safe_name(model)}.yaml", ModelConfig),
```

Replace the encoder `_require` (the one containing `bigru_attention`) with:

```python
    _require(
        m.encoder in ("bigru_attention", "transformer")
        and m.pretrained is False
        and m.classifier == "linear",
        "Use a scratch bigru_attention or transformer encoder and linear classifiers",
    )
    if m.encoder == "transformer":
        _require(
            _integer(m.num_heads)
            and m.hidden_dim % m.num_heads == 0
            and (m.hidden_dim // m.num_heads) % 2 == 0,
            "num_heads must divide hidden_dim and leave an even head dimension (RoPE)",
        )
        _require(
            _number(m.ffn_multiplier) and m.ffn_multiplier > 0 and _number(m.rope_theta)
            and m.rope_theta > 0,
            "ffn_multiplier and rope_theta must be positive",
        )
```

Create `configs/model_transformer.yaml`:

```yaml
encoder: transformer
pretrained: false
token_embedding_dim: 256
hidden_dim: 256
num_layers: 4
num_heads: 4
ffn_multiplier: 2.6666666666666665
rope_theta: 10000.0
dropout: 0.1
embedding_dim: 512
matryoshka_dimensions: [32, 64, 128, 256, 512]
classifier: linear
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_config.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/arxiv_mrl/utils/config.py configs/model_transformer.yaml tests/test_config.py
git commit -m "feat: transformer model config and checkpoint-compatible model comparison"
```

---

### Task 2: `Encoder` base class and `TransformerEncoder`

**Files:**
- Modify: `src/arxiv_mrl/models/encoder.py`
- Create: `tests/test_encoder.py`

- [ ] **Step 1: Write the failing tests** (`tests/test_encoder.py`)

```python
"""Transformer encoder building blocks and the encoder factory."""

import dataclasses
from pathlib import Path

import pytest
import torch

from arxiv_mrl.models.encoder import (
    BiGRUAttentionEncoder,
    Encoder,
    RotaryEmbedding,
    TransformerEncoder,
    build_encoder,
)
from arxiv_mrl.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
VOCAB = 40


def _model(**changes: object):  # noqa: ANN202
    cfg = load_config(ROOT, "baseline", model="model_transformer")
    return dataclasses.replace(cfg.model, hidden_dim=32, token_embedding_dim=32,
                               num_layers=2, dropout=0.0, **changes)


def test_transformer_shape_and_padding_invariance() -> None:
    encoder = TransformerEncoder(_model(), VOCAB).eval()
    tokens = torch.randint(2, VOCAB, (1, 6))
    padded = torch.cat([tokens, torch.zeros(1, 4, dtype=torch.long)], dim=1)
    mask = torch.arange(10).unsqueeze(0) < 6
    with torch.no_grad():
        short = encoder(tokens, torch.ones_like(tokens, dtype=torch.bool))
        long = encoder(padded, mask)
    assert short.shape == (1, 512)
    torch.testing.assert_close(short, long, atol=1e-5, rtol=1e-4)


def test_transformer_rejects_fully_masked_sequence() -> None:
    encoder = TransformerEncoder(_model(), VOCAB)
    with pytest.raises(ValueError, match="at least one"):
        encoder(torch.ones(1, 3, dtype=torch.long), torch.zeros(1, 3, dtype=torch.bool))


def test_transformer_is_order_sensitive() -> None:
    encoder = TransformerEncoder(_model(), VOCAB).eval()
    tokens = torch.randint(2, VOCAB, (1, 8))
    mask = torch.ones(1, 8, dtype=torch.bool)
    with torch.no_grad():
        a = encoder(tokens, mask)
        b = encoder(tokens.flip(1), mask)
    assert not torch.allclose(a, b, atol=1e-4)


def test_rope_scores_depend_only_on_relative_offset() -> None:
    rope = RotaryEmbedding(head_dim=8, theta=10000.0)
    vec = torch.randn(1, 1, 1, 8)
    q = vec.expand(1, 1, 12, 8).clone()
    k = torch.randn(1, 1, 1, 8).expand(1, 1, 12, 8).clone()
    q_rot, k_rot = rope(q, k)
    scores = q_rot @ k_rot.transpose(-1, -2)
    torch.testing.assert_close(scores[0, 0, 2, 1], scores[0, 0, 9, 8], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(scores[0, 0, 5, 2], scores[0, 0, 11, 8], atol=1e-5, rtol=1e-4)


def test_every_parameter_receives_gradient() -> None:
    encoder = TransformerEncoder(_model(), VOCAB)
    tokens = torch.randint(2, VOCAB, (3, 7))
    encoder(tokens, torch.ones_like(tokens, dtype=torch.bool)).sum().backward()
    missing = [n for n, p in encoder.named_parameters() if p.grad is None]
    assert not missing


def test_input_projection_when_embedding_dim_differs() -> None:
    encoder = TransformerEncoder(_model(token_embedding_dim=16), VOCAB)
    tokens = torch.randint(2, VOCAB, (2, 5))
    assert encoder(tokens, torch.ones_like(tokens, dtype=torch.bool)).shape == (2, 512)


def test_build_encoder_dispatches_on_config() -> None:
    transformer = build_encoder(_model(), VOCAB)
    bigru_cfg = dataclasses.replace(load_config(ROOT, "baseline").model, token_embedding_dim=16)
    bigru = build_encoder(bigru_cfg, VOCAB)
    assert isinstance(transformer, TransformerEncoder) and isinstance(transformer, Encoder)
    assert isinstance(bigru, BiGRUAttentionEncoder) and isinstance(bigru, Encoder)
    with pytest.raises(ValueError, match="encoder"):
        build_encoder(dataclasses.replace(bigru_cfg, encoder="lstm"), VOCAB)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_encoder.py -q`
Expected: FAIL (ImportError: `Encoder`, `RotaryEmbedding`, ...).

- [ ] **Step 3: Implement** in `src/arxiv_mrl/models/encoder.py`

Update the module docstring to `"""Scratch encoders: BiGRU + attention pooling, and a RoPE/RMSNorm/SwiGLU Transformer."""`. Add imports `import torch.nn.functional as F`. Add the base class above `BiGRUAttentionEncoder` and make the BiGRU inherit from it:

```python
class Encoder(nn.Module):
    """Shared contract: (token_ids [B,T], attention_mask [B,T]) -> unnormalized [B,embedding_dim]."""

    def __init__(self, config: ModelConfig, vocab_size: int, padding_idx: int = 0) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        self.padding_idx = padding_idx

    def forward(self, token_ids: Tensor, attention_mask: Tensor) -> Tensor:
        raise NotImplementedError
```

In `BiGRUAttentionEncoder`: `class BiGRUAttentionEncoder(Encoder):`; replace its `super().__init__()` and the three assignments (`self.config`, `self.vocab_size`, `self.padding_idx`) with `super().__init__(config, vocab_size, padding_idx)`. Nothing else in that class changes (parameter names stay identical, so checkpoints still load).

Append to the file:

```python
class RotaryEmbedding(nn.Module):
    """Rotary position embedding applied to q and k of shape [B, heads, T, head_dim]."""

    def __init__(self, head_dim: int, theta: float) -> None:
        super().__init__()
        inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
        positions = torch.arange(q.size(2), device=q.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(positions, self.inv_freq)  # [T, head_dim/2]
        cos, sin = freqs.cos(), freqs.sin()
        return self._rotate(q, cos, sin), self._rotate(k, cos, sin)

    @staticmethod
    def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
        rotated = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return rotated.flatten(-2).to(x.dtype)


class _SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, theta: float, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.rope = RotaryEmbedding(dim // heads, theta)

    def forward(self, x: Tensor, key_mask: Tensor) -> Tensor:
        batch, length, dim = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.heads, dim // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        q, k = self.rope(q, k)
        # key_mask [B,T] -> [B,1,1,T]; only keys are masked, so padded queries never see an empty row
        attended = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=key_mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(attended.transpose(1, 2).reshape(batch, length, dim))


class _SwiGLU(nn.Module):
    def __init__(self, dim: int, multiplier: float) -> None:
        super().__init__()
        hidden = -(-int(dim * multiplier) // 8) * 8  # round up to a multiple of 8
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class _Block(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        dim = config.hidden_dim
        self.attn_norm = nn.RMSNorm(dim)
        self.attn = _SelfAttention(dim, config.num_heads, config.rope_theta, config.dropout)
        self.mlp_norm = nn.RMSNorm(dim)
        self.mlp = _SwiGLU(dim, config.ffn_multiplier)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor, key_mask: Tensor) -> Tensor:
        x = x + self.dropout(self.attn(self.attn_norm(x), key_mask))
        return x + self.dropout(self.mlp(self.mlp_norm(x)))


class _AttentionPooling(nn.Module):
    """alpha_t = softmax_t(w^T tanh(W h_t)) over unmasked positions."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.vector = nn.Linear(dim, 1, bias=False)

    def forward(self, hidden: Tensor, mask: Tensor) -> Tensor:
        scores = self.vector(torch.tanh(self.proj(hidden))).squeeze(-1)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (weights * hidden).sum(dim=1)


class TransformerEncoder(Encoder):
    """Scratch token embedding -> pre-norm RoPE Transformer -> attention pooling -> projection."""

    def __init__(self, config: ModelConfig, vocab_size: int, padding_idx: int = 0) -> None:
        super().__init__(config, vocab_size, padding_idx)
        dim = config.hidden_dim
        self.embedding = nn.Embedding(
            vocab_size, config.token_embedding_dim, padding_idx=padding_idx
        )
        self.input_projection: nn.Module = (
            nn.Identity()
            if config.token_embedding_dim == dim
            else nn.Linear(config.token_embedding_dim, dim, bias=False)
        )
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(_Block(config) for _ in range(config.num_layers))
        self.final_norm = nn.RMSNorm(dim)
        self.pooling = _AttentionPooling(dim)
        self.output_dropout = nn.Dropout(config.dropout)
        self.projection: nn.Module = (
            nn.Identity() if dim == config.embedding_dim else nn.Linear(dim, config.embedding_dim)
        )
        self._init_weights()

    def _init_weights(self) -> None:
        depth_scale = (2 * self.config.num_layers) ** -0.5
        for module in self.modules():
            if isinstance(module, nn.Linear | nn.Embedding):
                nn.init.trunc_normal_(module.weight, std=0.02, a=-0.04, b=0.04)
        for block in self.blocks:
            block.attn.out.weight.data.mul_(depth_scale)
            block.mlp.down.weight.data.mul_(depth_scale)
        with torch.no_grad():
            self.embedding.weight[self.padding_idx].zero_()

    def forward(self, token_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """[B,T] token IDs + boolean mask -> [B,embedding_dim]. Padding is ignored throughout."""
        mask = attention_mask.bool()
        if bool((mask.sum(dim=1) == 0).any()):
            raise ValueError("Every sequence needs at least one unmasked token")
        hidden = self.input_projection(self.embedding_dropout(self.embedding(token_ids)))
        for block in self.blocks:
            hidden = block(hidden, mask)
        pooled = self.pooling(self.final_norm(hidden), mask)
        embedding: Tensor = self.projection(self.output_dropout(pooled))
        return embedding


def build_encoder(config: ModelConfig, vocab_size: int) -> Encoder:
    if config.encoder == "bigru_attention":
        return BiGRUAttentionEncoder(config, vocab_size)
    if config.encoder == "transformer":
        return TransformerEncoder(config, vocab_size)
    raise ValueError(f"Unknown encoder {config.encoder!r}")
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_encoder.py tests/test_training.py -q`
Expected: PASS (BiGRU tests in `test_training.py` unaffected).

- [ ] **Step 5: Commit**

```bash
git add src/arxiv_mrl/models/encoder.py tests/test_encoder.py
git commit -m "feat: add RoPE/RMSNorm/SwiGLU TransformerEncoder and build_encoder factory"
```

---

### Task 3: Wire the factory into training, pre-training and evaluation

**Files:**
- Modify: `src/arxiv_mrl/training/module.py:24,40`, `src/arxiv_mrl/training/pretrain.py:21,221,299`, `src/arxiv_mrl/evaluation/evaluator.py:23,71,159`, `src/arxiv_mrl/evaluation/extraction.py:16,108`, `src/arxiv_mrl/models/mrl.py:8,14`
- Test: `tests/test_training.py`, `tests/test_pretrain.py`

- [ ] **Step 1: Write the failing tests** (append to `tests/test_training.py`)

```python
@pytest.mark.parametrize("model_file", ["model", "model_transformer"])
def test_classifier_builds_and_runs_for_each_encoder(model_file: str) -> None:
    from arxiv_mrl.training.module import build_classifier

    cfg = load_config(REPO_ROOT, "hierarchy_mrl", model=model_file)
    cfg = dataclasses.replace(
        cfg, model=dataclasses.replace(cfg.model, hidden_dim=32, token_embedding_dim=16, dropout=0.0)
    )
    counts = {level: len(LABEL_MAPS[level]) for level in cfg.experiment.head_levels}
    model = build_classifier(cfg, VOCAB_SIZE, counts)
    batch = _batch()
    logits = model(batch["token_ids"], batch["attention_mask"])
    assert set(logits) == set(cfg.experiment.active_dimensions)
```

Append to `tests/test_pretrain.py` (reuse its existing config/helpers: inspect the file's local helper that builds a config and mirror it) a test that `load_pretrained_encoder_state` still accepts a checkpoint whose saved `model` dict lacks the new fields. Concretely, after producing `best_pre` in the existing fixture-based test, load it, delete `num_heads`, `ffn_multiplier`, `rope_theta` from `ckpt["arxiv_mrl"]["config"]["model"]`, `torch.save` it to a new path, and assert `load_pretrained_encoder_state(new_path, cfg, vocabulary)` returns a state dict.

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_training.py::test_classifier_builds_and_runs_for_each_encoder tests/test_pretrain.py -q`
Expected: FAIL (transformer config builds a BiGRU / old-checkpoint comparison fails).

- [ ] **Step 3: Implement**

- `training/module.py`: replace the import with `from arxiv_mrl.models.encoder import build_encoder` and the call with `build_encoder(config.model, vocab_size),`.
- `training/pretrain.py`: import `build_encoder`; `self.encoder = build_encoder(config.model, len(self.vocabulary))`; replace the comparison at line ~299 with
  `if not model_section_matches(meta["config"]["model"], config.to_dict()["model"]):` (import from `arxiv_mrl.utils.config`).
- `evaluation/evaluator.py`: import `build_encoder`; line ~159 `encoder = build_encoder(config.model, len(data.vocabulary))`. In the `for section in ("experiment", "model")` loop, compare with
  `saved[section] != current[section]` for `experiment`, and `not model_section_matches(saved["model"], current["model"])` for `model` (restructure as two explicit conditions sharing the same error message).
- `evaluation/extraction.py` and `models/mrl.py`: replace `BiGRUAttentionEncoder` with `Encoder` in the import and type hints.

- [ ] **Step 4: Run the full suite**

Run: `uv run pytest -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src tests
git commit -m "feat: build encoders through the factory; tolerate older model configs in checkpoints"
```

---

### Task 4: `--model` CLI flag and end-to-end smoke run

**Files:**
- Modify: `src/arxiv_mrl/cli.py:75,194`
- Test: `tests/test_cli.py`, `tests/test_training.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_cli.py` (mirror how existing tests there call `main`; `--validate-only` is the established pattern):

```python
def test_validate_with_transformer_model_config(capsys) -> None:  # noqa: ANN001
    from arxiv_mrl.cli import main

    main(["validate", "--experiment", "mrl", "--model", "model_transformer",
          "--root", str(ROOT), "--validate-only"])
    assert "Validated mrl" in capsys.readouterr().out
```

(If `tests/test_cli.py` lacks a `ROOT` name, define `ROOT = Path(__file__).resolve().parents[1]`; if `main` returns an exit code or logs rather than printing, assert on that instead, following the neighbouring tests.)

Append to `tests/test_training.py` a training smoke test by copying the existing end-to-end Lightning test (the one using `Trainer` on the synthetic cache, ~line 222) and changing its config loader to `load_config(REPO_ROOT, "hierarchy_mrl", model="model_transformer")` with `hidden_dim=32, token_embedding_dim=16, num_layers=2` overrides; assert the same outputs (checkpoint written, finite validation loss).

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_cli.py -q`
Expected: FAIL (`unrecognized arguments: --model`).

- [ ] **Step 3: Implement** in `cli.py`

After the `--experiment` argument add:

```python
    parser.add_argument(
        "--model", default="model", help="Model config name in configs/ (e.g. model_transformer)"
    )
```

and change the load call to `load_config(root, args.experiment, args.model)`.

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy src`
Expected: all PASS / clean. Fix any lint or type findings in the new code (e.g. `nn.Linear | nn.Embedding` in `isinstance`).

- [ ] **Step 5: Commit**

```bash
git add src/arxiv_mrl/cli.py tests
git commit -m "feat: --model flag selects the encoder config; transformer training smoke test"
```

---

### Task 5: Documentation

**Files:**
- Modify: `docs/02-architecture-and-benchmark.md` (section 2.1, line ~44), `README.md` (diagram near the top, Experiments section)

- [ ] **Step 1:** In section 2.1 describe both encoders. The BiGRU description should match the code (1 layer, hidden 256, `2H = 512`); add a `TransformerEncoder` paragraph: 4 pre-norm blocks, RMSNorm, RoPE multi-head self-attention, SwiGLU, attention pooling, projection to 512, selected with `--model model_transformer`.
- [ ] **Step 2:** In `README.md` add one line under the pipeline diagram (`BiGRU + attention encoder, or a RoPE Transformer via ARGS="--model model_transformer"`) and a short note that BiGRU and Transformer checkpoints of one experiment share an output folder, so evaluate with the matching `--model`.
- [ ] **Step 3: Commit**

```bash
git add docs/02-architecture-and-benchmark.md README.md
git commit -m "docs: describe the Transformer encoder and how to select it"
```

---

## Self-review

- **Spec coverage:** architecture (Task 2), interface/factory/call sites (Tasks 2-3), config + validation + defaults (Task 1), BiGRU default unchanged and checkpoints still loading (Tasks 1, 3), tests listed in the spec (Tasks 1-4), docs (Task 5). The spec's "warmup/cosine only if unstable" is deliberately not planned.
- **Placeholders:** the two test additions in Tasks 3-4 that copy an existing test refer to concrete neighbouring tests because their bodies were not reproduced here; the implementer must read them first.
- **Type consistency:** `Encoder`, `TransformerEncoder`, `RotaryEmbedding`, `build_encoder`, `model_section_matches` and the `model=` argument of `load_config` are named identically across tasks.
