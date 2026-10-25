"""Shared pytest fixtures for the test suite.

The ``mini_repo`` fixture sets up a temporary repository root with:
  - ``configs/``   (copied from the real configs)
  - ``data/raw/manifest.jsonl``  (populated from ``tests/fixtures/mini_corpus.jsonl``)
  - ``data/interim/taxonomy.json`` (copied from the real taxonomy)
  - ``data/processed/`` (empty, populated by preprocessing tests)

"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
MINI_CORPUS = FIXTURES_DIR / "mini_corpus.jsonl"


@pytest.fixture(scope="session")
def mini_corpus_path() -> Path:
    """Return the path to the tiny fixture corpus JSONL file."""
    if not MINI_CORPUS.exists():
        pytest.skip(
            f"Mini corpus not found at {MINI_CORPUS}. "
            "Run `python scripts/generate_mini_corpus.py` to create it."
        )
    return MINI_CORPUS


@pytest.fixture()
def mini_repo(tmp_path: Path, mini_corpus_path: Path) -> Path:
    """Return a temporary repository root pre-populated for pipeline tests.

    Layout::

        <tmp>/
          configs/
            data.yaml, model.yaml, training.yaml
            experiments/baseline.yaml ...
          data/
            raw/manifest.jsonl         ← mini_corpus content
            interim/taxonomy.json      ← copied from real taxonomy
            processed/                 ← empty
    """
    # -- configs
    configs_src = REPO_ROOT / "configs"
    configs_dst = tmp_path / "configs"
    shutil.copytree(configs_src, configs_dst)

    # -- raw manifest
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    shutil.copy(mini_corpus_path, raw_dir / "manifest.jsonl")

    # -- taxonomy
    interim_dir = tmp_path / "data" / "interim"
    interim_dir.mkdir(parents=True)
    taxonomy_src = REPO_ROOT / "data" / "interim" / "taxonomy.json"
    if taxonomy_src.exists():
        shutil.copy(taxonomy_src, interim_dir / "taxonomy.json")

    # -- processed dir (empty, tests populate it)
    (tmp_path / "data" / "processed").mkdir(parents=True)

    return tmp_path


@pytest.fixture()
def mini_records(mini_corpus_path: Path) -> list[dict]:
    """Return the fixture corpus as a list of record dicts."""
    records = []
    with mini_corpus_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
