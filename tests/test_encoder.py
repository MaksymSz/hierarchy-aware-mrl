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
from arxiv_mrl.utils.config import ModelConfig, load_config

ROOT = Path(__file__).resolve().parents[1]
VOCAB = 40


def _model(**changes: object) -> ModelConfig:
    cfg = load_config(ROOT, "baseline", model="model_transformer")
    values = {"hidden_dim": 32, "token_embedding_dim": 32, "num_layers": 2, "dropout": 0.0}
    return dataclasses.replace(cfg.model, **{**values, **changes})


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
    with torch.no_grad():  # the 0.02 init gives near-uniform attention; use sharper weights
        for p in encoder.parameters():
            if p.dim() > 1:
                p.normal_(0, 0.5)
    tokens = torch.randint(2, VOCAB, (1, 8))
    mask = torch.ones(1, 8, dtype=torch.bool)
    with torch.no_grad():
        a = encoder(tokens, mask)
        b = encoder(tokens.flip(1), mask)
    assert not torch.allclose(a, b, atol=1e-4)


def test_rope_scores_depend_only_on_relative_offset() -> None:
    rope = RotaryEmbedding(head_dim=8, theta=10000.0)
    q = torch.randn(1, 1, 1, 8).expand(1, 1, 12, 8).clone()
    k = torch.randn(1, 1, 1, 8).expand(1, 1, 12, 8).clone()
    q_rot, k_rot = rope(q, k)
    scores = q_rot @ k_rot.transpose(-1, -2)
    torch.testing.assert_close(scores[0, 0, 2, 1], scores[0, 0, 9, 8], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(scores[0, 0, 5, 2], scores[0, 0, 11, 8], atol=1e-5, rtol=1e-4)


def test_every_parameter_receives_gradient() -> None:
    encoder = TransformerEncoder(_model(), VOCAB)
    tokens = torch.randint(2, VOCAB, (3, 7))
    encoder(tokens, torch.ones_like(tokens, dtype=torch.bool)).sum().backward()
    assert not [n for n, p in encoder.named_parameters() if p.grad is None]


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
