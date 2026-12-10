"""Rule-based tokenizer for arXiv abstracts.

Submodules:
* :mod:`.constants` — pre-compiled regexes + span-overlap utility.
* :mod:`.config` — ``TokenizerConfig`` + YAML loading helper.
* :mod:`.tokenizer` — the ``Tokenizer`` class.
* :mod:`.api` — module-level ``tokenize()`` convenience function.
"""

from __future__ import annotations

from arxiv_mrl.data.tokenization.api import tokenize
from arxiv_mrl.data.tokenization.config import TokenizerConfig, load_tokenizer_config
from arxiv_mrl.data.tokenization.tokenizer import Tokenizer

__all__ = [
    "Tokenizer",
    "TokenizerConfig",
    "load_tokenizer_config",
    "tokenize",
]
