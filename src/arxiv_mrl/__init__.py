"""Hierarchical arXiv classification research components."""

import contextlib

# On macOS, importing torch before xgboost segfaults the first XGBoost fit
with contextlib.suppress(ImportError):
    import xgboost  # noqa: F401

__version__ = "0.1.0"
