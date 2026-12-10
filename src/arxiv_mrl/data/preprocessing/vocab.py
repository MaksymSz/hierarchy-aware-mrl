"""Vocabulary fitting (strictly on the train split)."""

from __future__ import annotations

import logging
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from arxiv_mrl.data.dataset import PaperRecord, compose_text

logger = logging.getLogger(__name__)


def fit_vocabulary(
    df: pd.DataFrame,
    min_freq: int,
    output_path: Path,
) -> Path:
    """Fit vocabulary strictly on training split and write in standard format."""
    train_df = df[df["split"] == "train"]
    total_counts: Counter[str] = Counter()
    doc_counts: Counter[str] = Counter()

    for _, row in tqdm(
        train_df.iterrows(), total=len(train_df), desc="Fitting vocabulary on train split"
    ):
        paper = PaperRecord(
            arxiv_id=str(row["arxiv_id"]),
            title=str(row["title"]),
            abstract=str(row["abstract"]),
            submitted_at=date.today(),
            primary_category=str(row["primary_category"]),
            categories=(str(row["primary_category"]),),
        )
        composed = compose_text(paper)
        words = composed.split()
        total_counts.update(words)
        doc_counts.update(set(words))

    filtered_words = [
        (w, total_counts[w], doc_counts[w]) for w, c in total_counts.items() if c >= min_freq
    ]
    filtered_words.sort(key=lambda item: (-item[1], item[0]))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write(f"{len(train_df)}\n")
        for word, count, doc_count in filtered_words:
            f.write(f"{word};{count};{doc_count}\n")

    logger.info(
        "Fitted vocabulary with %d tokens (min_freq=%d) -> %s",
        len(filtered_words),
        min_freq,
        output_path,
    )
    return output_path
