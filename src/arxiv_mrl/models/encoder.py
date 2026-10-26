"""Scratch token embedding -> bidirectional GRU -> masked additive attention -> projection."""

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from arxiv_mrl.utils.config import ModelConfig


class BiGRUAttentionEncoder(nn.Module):
    def __init__(self, config: ModelConfig, vocab_size: int, padding_idx: int = 0) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        self.padding_idx = padding_idx

        self.embedding = nn.Embedding(
            vocab_size, config.token_embedding_dim, padding_idx=padding_idx
        )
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
