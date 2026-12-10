"""Tokenized text views (parquet) for downstream modeling."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from arxiv_mrl.data.preprocessing.config import _load_preprocessing_config


def build_views(
    df: pd.DataFrame,
    root: Path,
    output_dir: Path,
) -> dict[str, Path]:
    """Tokenize abstracts, fit text pipeline on train split, and persist views to parquet."""
    from arxiv_mrl.data.text_pipeline import TextPipeline
    from arxiv_mrl.data.tokenization import TokenizerConfig, tokenize

    pre_cfg = _load_preprocessing_config(root)
    tok_kwargs = pre_cfg.get("tokenizer", {})
    tok_cfg = TokenizerConfig(**tok_kwargs)
    pipe = TextPipeline(pre_cfg)

    records = [dict(r) for r in df.to_dict("records")]
    token_lists = [tokenize(str(r.get("abstract", "")), tok_cfg) for r in records]

    train_indices = [i for i, r in enumerate(records) if r.get("split") == "train"]
    train_tokens = [token_lists[i] for i in train_indices]
    pipe.fit(train_tokens)

    views_batch = pipe.transform_batch(token_lists)

    views_dir = output_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: dict[str, Path] = {}

    ids = [str(r["arxiv_id"]) for r in records]
    splits = [str(r.get("split", "train")) for r in records]

    for view_name, transformed_tokens in views_batch.items():
        v_df = pd.DataFrame(
            {
                "arxiv_id": ids,
                "split": splits,
                "tokens": transformed_tokens,
            }
        )
        v_path = views_dir / f"{view_name}.parquet"
        v_df.to_parquet(v_path, index=False)
        saved_paths[view_name] = v_path

    pipe.save_domain_stopwords(output_dir)

    val_indices = [i for i, r in enumerate(records) if r.get("split") == "val"]
    val_tokens = [token_lists[i] for i in val_indices]
    train_vocab = {tok for doc in train_tokens for tok in doc}
    report = pipe.views_report(val_tokens, train_vocab=train_vocab)
    report_path = output_dir / "views_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return saved_paths
