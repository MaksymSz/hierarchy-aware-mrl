"""Scratch encoder, dimension/level heads and representation composition."""

from torch import Tensor

# Logits indexed by prefix width, then taxonomy level; values have shape [B,C_level].
HeadLogits = dict[int, dict[str, Tensor]]
