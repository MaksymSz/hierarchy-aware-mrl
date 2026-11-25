"""Records and tensor dataset contract; tokenization, POS tagging and on-disk caching."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
import json
import logging
from pathlib import Path
from typing import Any, TypedDict

import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset
from tqdm import tqdm

from arxiv_mrl.data.taxonomy import Taxonomy
from arxiv_mrl.utils.config import DataConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PaperRecord:
    """One canonical paper. submitted_at is the first submission, never an update date."""

    arxiv_id: str
    title: str
    abstract: str
    submitted_at: date
    primary_category: str
    categories: tuple[str, ...]


def compose_text(paper: PaperRecord) -> str:
    """Normalize whitespace independently, preserve case, then join title and abstract."""
    return f"{' '.join(paper.title.split())}\n\n{' '.join(paper.abstract.split())}"


class PaperExample(TypedDict):
    """One tokenized example with scalar labels per level, missing-level masks and POS counts."""

    token_ids: Tensor
    attention_mask: Tensor
    targets: dict[str, Tensor]
    target_mask: dict[str, Tensor]
    pos_bow: Tensor


class PaperBatch(PaperExample):
    """Collated tensors; masks distinguish padding and missing taxonomy levels.

    token_ids: [B,T] int64; attention_mask: [B,T] bool.
    Each target and target_mask is [B]; missing levels use a false mask,
    not an invented archive or a category repeated as its own parent.
    pos_bow: [B, D_pos] float32.
    """


def load_vocabulary(path: Path) -> dict[str, int]:
    """Load vocabulary.txt into a word -> integer index mapping.

    Index 0 is reserved for <pad>, index 1 for <unk>.
    """
    vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1}
    if not path.exists():
        return vocab
    lines = path.read_text(encoding="utf-8").splitlines()
    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue
        word = line.split(";")[0]
        if word not in vocab:
            vocab[word] = len(vocab)
    return vocab


def load_pos_vocabulary(path: Path) -> dict[str, int]:
    """Load pos_vocabulary.txt into a tag -> integer index mapping."""
    pos_vocab: dict[str, int] = {}
    if not path.exists():
        return pos_vocab
    for line in path.read_text(encoding="utf-8").splitlines():
        tag = line.strip()
        if tag and tag not in pos_vocab:
            pos_vocab[tag] = len(pos_vocab)
    return pos_vocab


def _ensure_nltk_resources() -> None:
    try:
        import nltk

        try:
            nltk.data.find("taggers/averaged_perceptron_tagger_eng")
        except LookupError:
            nltk.download("averaged_perceptron_tagger_eng", quiet=True)
    except ImportError:
        pass


def extract_pos_tags(words: list[str]) -> list[str]:
    """Extract POS tags from token sequence using NLTK."""
    if not words:
        return []
    _ensure_nltk_resources()
    try:
        import nltk

        tagged = nltk.pos_tag(words)
        return [tag for _, tag in tagged]
    except Exception:
        return []


def encode_paper_record(
    record: PaperRecord,
    *,
    vocabulary: Mapping[str, int],
    label_maps: Mapping[str, Mapping[str, int]],
    taxonomy: Taxonomy,
    max_tokens: int,
    pos_vocabulary: Mapping[str, int] | None = None,
) -> PaperExample:
    """Encode a PaperRecord into a tokenized PaperExample with targets and POS counts."""
    text = compose_text(record)
    words = text.split()[:max_tokens]

    unk_idx = vocabulary.get("<unk>", 1)
    token_id_list = [vocabulary.get(w, unk_idx) for w in words]
    if not token_id_list:
        token_id_list = [unk_idx]

    token_ids = torch.tensor(token_id_list, dtype=torch.long)
    attention_mask = torch.ones(len(token_id_list), dtype=torch.bool)

    targets: dict[str, Tensor] = {}
    target_mask: dict[str, Tensor] = {}

    try:
        path = taxonomy.path(record.primary_category)

        # Level: group
        grp_map = label_maps.get("group", {})
        if grp_map and path[0] in grp_map:
            targets["group"] = torch.tensor(grp_map[path[0]], dtype=torch.long)
            target_mask["group"] = torch.tensor(True, dtype=torch.bool)
        else:
            targets["group"] = torch.tensor(0, dtype=torch.long)
            target_mask["group"] = torch.tensor(False, dtype=torch.bool)

        # Level: archive
        arch_map = label_maps.get("archive", {})
        if len(path) == 3 and arch_map and path[1] in arch_map:
            targets["archive"] = torch.tensor(arch_map[path[1]], dtype=torch.long)
            target_mask["archive"] = torch.tensor(True, dtype=torch.bool)
        else:
            targets["archive"] = torch.tensor(0, dtype=torch.long)
            target_mask["archive"] = torch.tensor(False, dtype=torch.bool)

        # Level: category
        cat_map = label_maps.get("category", {})
        cat_id = path[-1]
        if cat_map and cat_id in cat_map:
            targets["category"] = torch.tensor(cat_map[cat_id], dtype=torch.long)
            target_mask["category"] = torch.tensor(True, dtype=torch.bool)
        else:
            targets["category"] = torch.tensor(0, dtype=torch.long)
            target_mask["category"] = torch.tensor(False, dtype=torch.bool)

    except (KeyError, ValueError):
        for lvl in ("group", "archive", "category"):
            targets[lvl] = torch.tensor(0, dtype=torch.long)
            target_mask[lvl] = torch.tensor(False, dtype=torch.bool)

    # POS distribution vector (pos_bow)
    if pos_vocabulary is not None and len(pos_vocabulary) > 0:
        pos_bow = torch.zeros(len(pos_vocabulary), dtype=torch.float32)
        tags = extract_pos_tags(words)
        for tag in tags:
            idx = pos_vocabulary.get(tag)
            if idx is not None:
                pos_bow[idx] += 1.0
    else:
        pos_bow = torch.zeros(0, dtype=torch.float32)

    return PaperExample(
        token_ids=token_ids,
        attention_mask=attention_mask,
        targets=targets,
        target_mask=target_mask,
        pos_bow=pos_bow,
    )


def collate_fn(batch: Sequence[PaperExample]) -> PaperBatch:
    """Collate sequence of PaperExample items into a padded PaperBatch."""
    if not batch:
        raise ValueError("Cannot collate empty batch")

    padded_token_ids = torch.nn.utils.rnn.pad_sequence(
        [item["token_ids"] for item in batch],
        batch_first=True,
        padding_value=0,
    )
    padded_attention_mask = torch.nn.utils.rnn.pad_sequence(
        [item["attention_mask"] for item in batch],
        batch_first=True,
        padding_value=False,
    )

    levels = tuple(batch[0]["targets"].keys())
    targets: dict[str, Tensor] = {}
    target_mask: dict[str, Tensor] = {}

    for lvl in levels:
        targets[lvl] = torch.stack([item["targets"][lvl] for item in batch])
        target_mask[lvl] = torch.stack([item["target_mask"][lvl] for item in batch])

    pos_bow = torch.stack([item["pos_bow"] for item in batch])

    return PaperBatch(
        token_ids=padded_token_ids,
        attention_mask=padded_attention_mask,
        targets=targets,
        target_mask=target_mask,
        pos_bow=pos_bow,
    )


class PaperDataset(Dataset[PaperExample]):
    """Convert records into examples using a train-only fitted vocabulary or on-disk cache."""

    def __init__(
        self,
        records: Sequence[PaperRecord],
        *,
        vocabulary: Mapping[str, int],
        label_maps: Mapping[str, Mapping[str, int]],
        taxonomy: Taxonomy,
        max_tokens: int,
        tensor_cache_dir: Path | None = None,
        pos_vocabulary: Mapping[str, int] | None = None,
    ) -> None:
        self.records = records
        self.vocabulary = vocabulary
        self.label_maps = label_maps
        self.taxonomy = taxonomy
        self.max_tokens = max_tokens
        self.tensor_cache_dir = tensor_cache_dir
        self.pos_vocabulary = pos_vocabulary

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> PaperExample:
        if index < 0 or index >= len(self.records):
            raise IndexError(f"Index {index} out of range for dataset of size {len(self.records)}")

        if self.tensor_cache_dir is not None:
            cache_file = self.tensor_cache_dir / f"{index}.pt"
            if cache_file.exists():
                loaded: Any = torch.load(cache_file, weights_only=False)
                return PaperExample(
                    token_ids=loaded["token_ids"],
                    attention_mask=loaded["attention_mask"],
                    targets=loaded["targets"],
                    target_mask=loaded["target_mask"],
                    pos_bow=loaded["pos_bow"],
                )

        return encode_paper_record(
            self.records[index],
            vocabulary=self.vocabulary,
            label_maps=self.label_maps,
            taxonomy=self.taxonomy,
            max_tokens=self.max_tokens,
            pos_vocabulary=self.pos_vocabulary,
        )


def build_tensor_cache(
    config: DataConfig,
    root: Path,
) -> dict[str, int]:
    """Pre-compute all tokenized tensors and save as .pt files under data/processed/tensors/<split>/."""
    processed_dir = root / config.processed_dir
    manifest_pkl = processed_dir / "manifest.pkl"
    vocab_file = processed_dir / "vocabulary.txt"
    label_maps_file = processed_dir / "label_maps.json"
    taxonomy_file = root / config.taxonomy_file
    pos_vocab_file = processed_dir / "pos_vocabulary.txt"

    if not manifest_pkl.exists():
        raise FileNotFoundError(f"Processed manifest missing: {manifest_pkl}")
    if not vocab_file.exists():
        raise FileNotFoundError(f"Vocabulary missing: {vocab_file}")
    if not label_maps_file.exists():
        raise FileNotFoundError(f"Label maps missing: {label_maps_file}")
    if not taxonomy_file.exists():
        raise FileNotFoundError(f"Taxonomy missing: {taxonomy_file}")

    df: pd.DataFrame = pd.read_pickle(manifest_pkl)
    vocabulary = load_vocabulary(vocab_file)
    label_maps: dict[str, dict[str, int]] = json.loads(label_maps_file.read_text(encoding="utf-8"))
    taxonomy = Taxonomy.from_json(taxonomy_file).with_synthetic_other()

    # 1. Fit POS vocabulary from train split if not already present
    train_df = df[df["split"] == "train"]
    if pos_vocab_file.exists():
        pos_vocabulary = load_pos_vocabulary(pos_vocab_file)
    else:
        logger.info("Fitting POS vocabulary on training split...")
        unique_pos_tags: set[str] = set()
        for _, row in tqdm(
            train_df.iterrows(), total=len(train_df), desc="Extracting training POS tags"
        ):
            paper_text = f"{str(row['title'])} {str(row['abstract'])}"
            words = paper_text.split()[: config.max_tokens]
            unique_pos_tags.update(extract_pos_tags(words))

        sorted_tags = sorted(unique_pos_tags)
        pos_vocab_file.write_text("\n".join(sorted_tags) + "\n", encoding="utf-8")
        pos_vocabulary = {t: i for i, t in enumerate(sorted_tags)}
        logger.info("Saved %d POS tags to %s", len(sorted_tags), pos_vocab_file)

    counts: dict[str, int] = {}

    # 2. Cache tensors per split
    for split_name in ("train", "val", "test"):
        split_df = df[df["split"] == split_name].reset_index(drop=True)
        split_cache_dir = processed_dir / "tensors" / split_name
        split_cache_dir.mkdir(parents=True, exist_ok=True)

        cached_count = 0
        for idx, row in tqdm(
            split_df.iterrows(), total=len(split_df), desc=f"Caching tensors [{split_name}]"
        ):
            target_pt = split_cache_dir / f"{idx}.pt"
            if target_pt.exists():
                cached_count += 1
                continue

            sub_str = str(row["submitted_at"])
            try:
                sub_date = date.fromisoformat(sub_str[:10])
            except ValueError:
                sub_date = date.today()

            raw_cats = row.get("categories", [str(row["primary_category"])])
            if isinstance(raw_cats, (list, tuple)):
                cats = tuple(str(c) for c in raw_cats)
            else:
                cats = (str(row["primary_category"]),)

            record = PaperRecord(
                arxiv_id=str(row["arxiv_id"]),
                title=str(row["title"]),
                abstract=str(row["abstract"]),
                submitted_at=sub_date,
                primary_category=str(row["primary_category"]),
                categories=cats,
            )

            example = encode_paper_record(
                record,
                vocabulary=vocabulary,
                label_maps=label_maps,
                taxonomy=taxonomy,
                max_tokens=config.max_tokens,
                pos_vocabulary=pos_vocabulary,
            )

            torch.save(example, target_pt)
            cached_count += 1

        counts[split_name] = cached_count
        logger.info("Cached %d tensors for split '%s' at %s", cached_count, split_name, split_cache_dir)

    return counts
