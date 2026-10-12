"""Future scratch token embedding -> bidirectional GRU -> masked attention -> projection."""

from torch import Tensor, nn

from arxiv_mrl.utils.config import ModelConfig


class BiGRUAttentionEncoder(nn.Module):
    def __init__(self, config: ModelConfig, vocab_size: int, padding_idx: int = 0) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        self.padding_idx = padding_idx

    def forward(self, token_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """[B,T] token IDs + boolean mask -> [B,512] embedding. Ignore padding in attention."""
        raise NotImplementedError("Scratch BiGRU and attention pooling are not implemented")
