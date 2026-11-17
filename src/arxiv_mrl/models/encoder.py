"""Scratch encoders: BiGRU + attention pooling, and a RoPE/RMSNorm/SwiGLU Transformer."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from arxiv_mrl.utils.config import ModelConfig


class Encoder(nn.Module):
    """Contract: (token_ids [B,T], attention_mask [B,T]) -> unnormalized [B,embedding_dim]."""

    def __init__(self, config: ModelConfig, vocab_size: int, padding_idx: int = 0) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        self.padding_idx = padding_idx

    def forward(self, token_ids: Tensor, attention_mask: Tensor) -> Tensor:
        raise NotImplementedError


class BiGRUAttentionEncoder(Encoder):
    def __init__(self, config: ModelConfig, vocab_size: int, padding_idx: int = 0) -> None:
        super().__init__(config, vocab_size, padding_idx)

        self.embedding = nn.Embedding(
            vocab_size, config.token_embedding_dim, padding_idx=padding_idx
        )
        if config.embedding_init_std != 1.0:  # 1.0 keeps torch's default init (and RNG stream)
            nn.init.normal_(self.embedding.weight, std=config.embedding_init_std)
            with torch.no_grad():
                self.embedding.weight[padding_idx].zero_()
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.gru = nn.GRU(
            config.token_embedding_dim,
            config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        states = 2 * config.hidden_dim
        # alpha_t = softmax_t(w^T tanh(W h_t))
        self.attention_proj = nn.Linear(states, states)
        self.attention_vector = nn.Linear(states, 1, bias=False)
        self.output_dropout = nn.Dropout(config.dropout)
        self.projection: nn.Module = (
            nn.Identity()
            if states == config.embedding_dim
            else nn.Linear(states, config.embedding_dim)
        )

    def forward(self, token_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """[B,T] token IDs + boolean mask -> [B,512] embedding. Ignore padding in attention."""
        mask = attention_mask.bool()
        lengths = mask.sum(dim=1)
        if bool((lengths == 0).any()):
            raise ValueError("Every sequence needs at least one unmasked token")

        embedded = self.embedding_dropout(self.embedding(token_ids))
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.gru(packed)
        hidden, _ = pad_packed_sequence(
            packed_out, batch_first=True, total_length=token_ids.size(1)
        )

        scores = self.attention_vector(torch.tanh(self.attention_proj(hidden))).squeeze(-1)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (weights * hidden).sum(dim=1)
        embedding: Tensor = self.projection(self.output_dropout(pooled))
        return embedding


class RotaryEmbedding(nn.Module):
    """Rotary position embedding applied to q and k of shape [B, heads, T, head_dim]."""

    inv_freq: Tensor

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
        # Only keys are masked, so a padded query row never has an empty softmax.
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=key_mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        out: Tensor = self.out(attended.transpose(1, 2).reshape(batch, length, dim))
        return out


class _SwiGLU(nn.Module):
    def __init__(self, dim: int, multiplier: float) -> None:
        super().__init__()
        hidden = -(-int(dim * multiplier) // 8) * 8  # round up to a multiple of 8
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        out: Tensor = self.down(F.silu(gate) * up)
        return out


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
        out: Tensor = x + self.dropout(self.mlp(self.mlp_norm(x)))
        return out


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
        pooled: Tensor = (weights * hidden).sum(dim=1)
        return pooled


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
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, nn.Linear | nn.Embedding):
                    nn.init.trunc_normal_(module.weight, std=0.02, a=-0.04, b=0.04)
            for block in self.blocks:
                assert isinstance(block, _Block)
                block.attn.out.weight.mul_(depth_scale)
                block.mlp.down.weight.mul_(depth_scale)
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
