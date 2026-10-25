#!/usr/bin/env python3
"""Generate tests/fixtures/mini_corpus.jsonl from the real raw manifests.

Samples ≥ 4 groups, ≥ 12 categories, ~400 records total.
Introduces some synthetic duplicates and versioned IDs for test coverage.

Run from the repo root:
    python scripts/generate_mini_corpus.py
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = ROOT / "tests" / "fixtures"
MINI_CORPUS = FIXTURES_DIR / "mini_corpus.jsonl"
TARGET = 400
SEED = 42

LEGACY_PATCHES = [
    ("alg-geom", "math.AG"),
    ("cmp-lg", "cs.CL"),
    ("chao-dyn", "nlin.CD"),
]

CROSSLIST_EXAMPLES = [
    {"cs.LG", "stat.ML"},
    {"math.CO", "cs.DM"},
]


def _load_domain_manifest(domain: str) -> list[dict]:
    p = ROOT / "data" / "raw" / f"manifest_{domain}.jsonl"
    if not p.exists():
        return []
    records = []
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records


def main() -> None:
    random.seed(SEED)
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)

    domains = ["cs", "math", "physics", "stat", "eess", "q-bio", "q-fin", "econ"]
    domain_records: dict[str, list[dict]] = {}
    for d in domains:
        recs = _load_domain_manifest(d)
        if recs:
            domain_records[d] = recs
            print(f"  {d}: {len(recs)} records")

    if not domain_records:
        print("ERROR: No domain manifests found. Run 'make collect' first.", file=sys.stderr)
        sys.exit(1)

    per_domain = max(1, TARGET // len(domain_records))
    sample: list[dict] = []
    for _d, recs in domain_records.items():
        chunk = random.sample(recs, min(per_domain, len(recs)))
        sample.extend(chunk)

    random.shuffle(sample)
    sample = sample[:TARGET]

    if len(sample) >= 4:
        dup = dict(sample[0])
        raw_id = dup["arxiv_id"]
        dup["arxiv_id"] = re.sub(r"v\d+$", "", raw_id) + "v3"
        sample.insert(2, dup)

        dup2 = dict(sample[1])
        dup2["arxiv_id"] = "9999.99999"
        sample.insert(3, dup2)

    for i, (legacy_cat, modern_cat) in enumerate(LEGACY_PATCHES):
        if i < len(sample):
            patched = dict(sample[-(i + 1)])
            patched["primary_category"] = legacy_cat
            patched["categories"] = [legacy_cat, modern_cat]
            sample[-(i + 1)] = patched

    with MINI_CORPUS.open("w", encoding="utf-8") as out:
        for rec in sample:
            out.write(json.dumps(rec) + "\n")

    cats = {r["primary_category"] for r in sample}
    groups = {c.split(".")[0] if "." in c else c for c in cats}
    print(f"\nWrote {len(sample)} records to {MINI_CORPUS}")
    print(f"  Primary categories: {len(cats)}")
    print(f"  Groups: {len(groups)} → {sorted(groups)}")
    print(f"  Domains represented: {len(domain_records)}")

    if len(groups) < 4:
        print(
            f"WARNING: Only {len(groups)} groups covered (need ≥ 4). "
            "Collect more domains and re-run.",
            file=sys.stderr,
        )
    if len(cats) < 12:
        print(
            f"WARNING: Only {len(cats)} categories covered (need ≥ 12).",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
