"""Two-pass deduplication (canonical arXiv ID, then normalized text hash)."""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from tqdm import tqdm

from arxiv_mrl.data.collector import canonicalize_arxiv_id, clean_text

logger = logging.getLogger(__name__)


def deduplicate_records(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Two-pass deduplication:

    Pass 1: group by canonical ID, keep record with earliest submitted_at.
    Pass 2: group by normalized text hash, keep lowest canonical ID with earliest date.
    """

    # Pass 1: Canonical ID
    by_canonical: dict[str, dict[str, Any]] = {}
    for r in tqdm(records, desc="Deduplication Pass 1 (Canonical ID)"):
        raw_id = str(r["arxiv_id"])
        cid = canonicalize_arxiv_id(raw_id)
        if cid not in by_canonical:
            by_canonical[cid] = r
        else:
            existing = by_canonical[cid]
            if (str(r["submitted_at"]), str(r["arxiv_id"])) < (
                str(existing["submitted_at"]),
                str(existing["arxiv_id"]),
            ):
                by_canonical[cid] = r

    pass1_records = list(by_canonical.values())

    # Pass 2: Normalized text hash
    by_hash: dict[str, dict[str, Any]] = {}
    for r in tqdm(pass1_records, desc="Deduplication Pass 2 (Text Hash)"):
        norm_title = clean_text(str(r.get("title", "")))
        norm_abstract = clean_text(str(r.get("abstract", "")))
        text_signature = f"{norm_title} {norm_abstract}".encode()
        h = hashlib.sha256(text_signature).hexdigest()

        cid = canonicalize_arxiv_id(str(r["arxiv_id"]))
        if h not in by_hash:
            by_hash[h] = r
        else:
            existing = by_hash[h]
            existing_cid = canonicalize_arxiv_id(str(existing["arxiv_id"]))
            if (str(r["submitted_at"]), cid) < (str(existing["submitted_at"]), existing_cid):
                by_hash[h] = r

    deduped = sorted(
        by_hash.values(),
        key=lambda r: (str(r["submitted_at"]), canonicalize_arxiv_id(str(r["arxiv_id"]))),
    )
    logger.info(
        "Deduplication complete: %d raw -> %d after pass 1 -> %d after pass 2",
        len(records),
        len(pass1_records),
        len(deduped),
    )
    return deduped
