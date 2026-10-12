"""Records and tensor dataset contract; no tokenization implementation yet."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import TypedDict

from torch import Tensor
from torch.utils.data import Dataset

from arxiv_mrl.data.taxonomy import Taxonomy


@dataclass(frozen=True)
class PaperRecord:
    """One canonical paper. submitted_at is the first submission, never an update date."""

    arxiv_id: str
    title: str
    abstract: str
    submitted_at: date
    primary_category: str
    categories: tuple[str, ...]


class PaperExample(TypedDict):
    """One tokenized example with scalar labels per level and missing-level masks."""

    token_ids: Tensor
    attention_mask: Tensor
    targets: dict[str, Tensor]
    target_mask: dict[str, Tensor]


class PaperBatch(PaperExample):
    """Collated tensors; masks distinguish padding and missing taxonomy levels.

    token_ids: [B,T] int64; attention_mask: [B,T] bool.
    Each target and target_mask is [B]; missing levels use a false mask,
    not an invented archive or a category repeated as its own parent.
    """

class PaperDataset(Dataset[PaperExample]):
    """Convert records into examples using a train-only fitted vocabulary."""

    def __init__(
        self, records: Sequence[PaperRecord], *, vocabulary: Mapping[str, int],
        label_maps: Mapping[str, Mapping[str, int]], taxonomy: Taxonomy, max_tokens: int,
    ) -> None:
        self.records = records
        self.vocabulary = vocabulary
        self.label_maps = label_maps
        self.taxonomy = taxonomy
        self.max_tokens = max_tokens

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> PaperExample:
        raise NotImplementedError("Tokenization and taxonomy target encoding are not implemented")
