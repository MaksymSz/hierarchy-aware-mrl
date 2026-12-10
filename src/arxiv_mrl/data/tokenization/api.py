"""Module-level ``tokenize()`` convenience function with a cached default tokenizer."""

from __future__ import annotations

from arxiv_mrl.data.tokenization.config import TokenizerConfig
from arxiv_mrl.data.tokenization.tokenizer import Tokenizer

_DEFAULT_TOKENIZER: Tokenizer | None = None


def tokenize(text: str, cfg: TokenizerConfig | None = None) -> list[str]:
    """Module-level tokenize function.

    Uses a cached default :class:`Tokenizer` when *cfg* is ``None``.
    """
    global _DEFAULT_TOKENIZER
    if cfg is None:
        if _DEFAULT_TOKENIZER is None:
            _DEFAULT_TOKENIZER = Tokenizer()
        return _DEFAULT_TOKENIZER.tokenize(text)
    return Tokenizer(cfg).tokenize(text)
