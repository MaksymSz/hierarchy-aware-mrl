# Modern from-scratch Transformer encoder

Date: 2026-11-17

## Goal

Add a modern Transformer encoder, trained from scratch, next to the existing
`BiGRUAttentionEncoder`. The BiGRU stays as the comparison point. No pretrained weights are used,
so the project's "no pretrained language model for core encoders" premise still holds.

## Architecture: `TransformerEncoder` (`src/arxiv_mrl/models/encoder.py`)

Based on ModernBERT and NomicBERT, scaled down for roughly 200k abstracts.

- Token embedding only. Positions come from rotary embeddings (RoPE); there is no learned position table.
- Pre-norm blocks with RMSNorm, multi-head self-attention with RoPE, and a SwiGLU feed-forward layer.
  No biases. Attention uses `F.scaled_dot_product_attention` with the padding mask.
- Default size: 4 layers, `d_model` 256, 4 heads, FFN width about 8/3 * `d_model`, dropout 0.1
  (about 3-5M parameters). Maximum sequence length is `data.max_tokens` (512).
- Pooling and output are identical to the BiGRU: masked additive attention pooling, then a projection to
  `embedding_dim` (512). The two encoders differ only in the backbone.
- Initialization: truncated normal, with output projections scaled by depth.

## Interface

- Both encoders share a base class `Encoder` with
  `forward(token_ids, attention_mask) -> [B, embedding_dim]`, and expose `config`, `vocab_size`
  and `padding_idx`.
- `build_encoder(config.model, vocab_size)` dispatches on `config.model.encoder`. It replaces the direct
  `BiGRUAttentionEncoder(...)` calls in `training/module.py`, `training/pretrain.py`,
  `evaluation/evaluator.py`, and the type hints in `evaluation/extraction.py` and `models/mrl.py`.
- `PaperClassifier`, the MRL prefixes, heads and losses are unchanged.

## Configuration

- `ModelConfig` gains `num_heads` (default 4), `ffn_multiplier` (default 8/3) and `rope_theta`
  (default 10000.0), all with defaults so existing YAML still loads.
- `hidden_dim` and `num_layers` are reused as the Transformer's `d_model` and depth.
- The validator at `utils/config.py:266` accepts `encoder` in {`bigru_attention`, `transformer`}.
  The `hidden_dim % num_heads == 0` requirement and an even head dimension (needed for RoPE) are validated.
- `configs/model.yaml` stays on `bigru_attention`. The Transformer is selected by an `encoder: transformer`
  override or an experiment variant, so default behaviour does not change.
- Existing BiGRU checkpoints keep loading. The evaluator builds the encoder class from the checkpoint's
  stored config.

## Testing

- Output shape, and invariance of the output to the amount of padding.
- RoPE relative-position property.
- Gradient flow to all parameters.
- Factory dispatch, and rejection of invalid configs.
- The existing encoder cases in `tests/test_training.py` run over both encoders.
- Smoke run on the mini corpus for contrastive pre-training and supervised training.

## Documentation

Update `docs/02-architecture-and-benchmark.md` (section 2.1 describes a 2-layer BiGRU that no longer matches
the code) and the README encoder description.

## Risks and non-goals

- A from-scratch Transformer may not beat the BiGRU on this corpus size. That is a valid result and both
  encoders remain available for comparison.
- It will likely need a lower learning rate and a warmup/cosine schedule than the current 1e-3. This is added
  only if the smoke run shows instability.
- Out of scope: pretrained backbones, changes to the heads, losses, benchmark, or data pipeline.
