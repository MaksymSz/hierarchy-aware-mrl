"""Unit tests for the arXiv OAI-PMH metadata collector."""

import dataclasses
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from arxiv_mrl.data.collector import (
    ArxivCollector,
    canonicalize_arxiv_id,
    clean_text,
)
from arxiv_mrl.utils.config import DataConfig

SAMPLE_OAI_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
    <responseDate>2026-10-17T20:00:00Z</responseDate>
    <request verb="ListRecords" metadataPrefix="arXiv">http://oaipmh.arxiv.org/oai</request>
    <ListRecords>
        <record>
            <header status="deleted">
                <identifier>oai:arXiv.org:deleted/0001</identifier>
                <datestamp>2020-01-01</datestamp>
            </header>
        </record>
        <record>
            <header>
                <identifier>oai:arXiv.org:2301.00001v2</identifier>
                <datestamp>2023-01-05</datestamp>
            </header>
            <metadata>
                <arXiv xmlns="http://arxiv.org/OAI/arXiv/">
                    <id>2301.00001v2</id>
                    <created>2023-01-01</created>
                    <title>Sample   Paper  One\nwith ligature: \xef\xac\x81le</title>
                    <categories>cs.LG cs.AI math.ST</categories>
                    <abstract>  This is a   test abstract\n  with multiple lines.  </abstract>
                </arXiv>
            </metadata>
        </record>
        <record>
            <header>
                <identifier>oai:arXiv.org:2301.00002</identifier>
                <datestamp>2023-01-02</datestamp>
            </header>
            <metadata>
                <arXiv xmlns="http://arxiv.org/OAI/arXiv/">
                    <id>2301.00002</id>
                    <created>2023-01-02</created>
                    <title>Sample Paper Two</title>
                    <categories>physics.soc-ph</categories>
                    <abstract>Second paper abstract.</abstract>
                </arXiv>
            </metadata>
        </record>
        <resumptionToken cursor="0" completeListSize="100">token_page_2</resumptionToken>
    </ListRecords>
</OAI-PMH>
"""

SAMPLE_OAI_PAGE_2_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
    <responseDate>2026-10-17T20:01:00Z</responseDate>
    <ListRecords>
        <record>
            <header>
                <identifier>oai:arXiv.org:2301.00003</identifier>
                <datestamp>2023-01-03</datestamp>
            </header>
            <metadata>
                <arXiv xmlns="http://arxiv.org/OAI/arXiv/">
                    <id>2301.00003</id>
                    <created>2023-01-03</created>
                    <title>Sample Paper Three</title>
                    <categories>math.PR</categories>
                    <abstract>Third paper abstract.</abstract>
                </arXiv>
            </metadata>
        </record>
    </ListRecords>
</OAI-PMH>
"""


def create_test_config(target_papers: int = 2) -> DataConfig:
    return DataConfig(
        source="arxiv_oai",
        metadata_url="https://oaipmh.arxiv.org/oai",
        target_papers=target_papers,
        raw_dir="data/raw",
        interim_dir="data/interim",
        processed_dir="data/processed",
        taxonomy_file="data/interim/taxonomy.json",
        task="primary_category",
        text_fields=("title", "abstract"),
        split_strategy="chronological",
        split_ratios=(0.8, 0.1, 0.1),
        date_field="submitted_at",
        deduplication=("arxiv_id_without_version", "normalized_text_hash"),
        max_tokens=512,
        min_token_frequency=2,
    )


def test_clean_text() -> None:
    raw = "The  \ufb01rst \t word \n and   second"
    cleaned = clean_text(raw)
    assert cleaned == "The first word and second"


def test_canonicalize_arxiv_id() -> None:
    assert canonicalize_arxiv_id("2301.12345v3") == "2301.12345"
    assert canonicalize_arxiv_id("2301.12345v1") == "2301.12345"
    assert canonicalize_arxiv_id("2301.12345") == "2301.12345"
    assert canonicalize_arxiv_id("math/0211123v2") == "math/0211123"


def test_collect_writes_manifest_records_and_provenance(tmp_path: Path) -> None:
    config = create_test_config(target_papers=2)
    collector = ArxivCollector(config)
    collector.min_request_interval = 0.0

    with patch.object(collector, "_fetch_page", return_value=SAMPLE_OAI_XML):
        manifest_path = collector.collect(tmp_path)

    assert manifest_path.is_file()
    lines = manifest_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2

    first_entry = json.loads(lines[0])
    assert first_entry["arxiv_id"] == "2301.00001v2"
    assert first_entry["primary_category"] == "cs.LG"
    assert first_entry["categories"] == ["cs.LG", "cs.AI", "math.ST"]
    assert "file" in first_entry["title"]
    assert first_entry["submitted_at"] == "2023-01-01"

    record_file = tmp_path / first_entry["raw_file"]
    assert record_file.is_file()
    record_data = json.loads(record_file.read_text(encoding="utf-8"))
    assert record_data["arxiv_id"] == "2301.00001v2"
    assert record_data["submitted_at"] == "2023-01-01"

    prov_file = tmp_path / "data/raw/provenance_all.json"
    assert prov_file.is_file()
    prov_data = json.loads(prov_file.read_text(encoding="utf-8"))
    assert prov_data["source"] == "arxiv_oai"
    assert prov_data["total_records"] == 2
    assert "fetched_at_utc" in prov_data

    pages = list((tmp_path / "data/raw/pages/all").glob("*.xml"))
    assert len(pages) == 1

    logs = list((tmp_path / "logs/collect").glob("*.log"))
    assert len(logs) == 1


def test_collect_resumption_and_idempotence(tmp_path: Path) -> None:
    config = create_test_config(target_papers=3)
    collector = ArxivCollector(config)
    collector.min_request_interval = 0.0

    # Step 1: Collect first batch (target=2 papers)
    collector_first = ArxivCollector(dataclasses.replace(config, target_papers=2))
    collector_first.min_request_interval = 0.0
    with patch.object(collector_first, "_fetch_page", return_value=SAMPLE_OAI_XML):
        collector_first.collect(tmp_path)

    token_file = tmp_path / "data/raw/resumption_token_all.txt"
    assert token_file.is_file()
    assert token_file.read_text(encoding="utf-8").strip() == "token_page_2"

    # Step 2: Resume to collect up to 3 papers using page 2
    mock_fetch = MagicMock(return_value=SAMPLE_OAI_PAGE_2_XML)
    with patch.object(collector, "_fetch_page", mock_fetch):
        manifest_path = collector.collect(tmp_path)

    mock_fetch.assert_called_with("token_page_2", oai_set=None, from_date=None, until_date=None)

    lines = manifest_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3

    assert not token_file.exists()

    # Step 3: Run again when target already satisfied (idempotent, 0 calls to _fetch_page)
    mock_fetch.reset_mock()
    with patch.object(collector, "_fetch_page", mock_fetch):
        collector.collect(tmp_path)
    mock_fetch.assert_not_called()


def test_collect_steps_granular(tmp_path: Path) -> None:
    config = create_test_config(target_papers=2)
    collector = ArxivCollector(config)
    collector.min_request_interval = 0.0

    with patch.object(collector, "_fetch_page", return_value=SAMPLE_OAI_XML):
        # Step 1: harvest
        collector.collect(tmp_path, step="harvest")
        pages = list((tmp_path / "data/raw/pages/all").glob("*.xml"))
        assert len(pages) == 1
        assert len(list((tmp_path / "data/raw/records/all").glob("**/*.json"))) == 0

        # Step 2: clean
        collector.collect(tmp_path, step="clean")
        records = list((tmp_path / "data/raw/records/all").glob("**/*.json"))
        assert len(records) == 2
        assert not (tmp_path / "data/raw/manifest.jsonl").exists()

        # Step 3: manifest
        manifest_path = collector.collect(tmp_path, step="manifest")
        assert manifest_path.is_file()
        lines = manifest_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2


def test_collect_target_override(tmp_path: Path) -> None:
    config = create_test_config(target_papers=100)
    collector = ArxivCollector(config)
    collector.min_request_interval = 0.0

    with patch.object(collector, "_fetch_page", return_value=SAMPLE_OAI_XML):
        manifest_path = collector.collect(tmp_path, target_papers=1)

    lines = manifest_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
