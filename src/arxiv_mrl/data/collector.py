"""Resumable, rate-limited arXiv OAI-PMH metadata harvesting."""

from collections import Counter
import dataclasses
import datetime
import hashlib
import json
import logging
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from tqdm import tqdm

from arxiv_mrl.data.dataset import PaperRecord
from arxiv_mrl.utils.config import DataConfig
from arxiv_mrl.utils.logging import configure_logging, get_timestamped_log_file

logger = logging.getLogger(__name__)

OAI_NS = "http://www.openarchives.org/OAI/2.0/"
ARXIV_NS = "http://arxiv.org/OAI/arXiv/"


def clean_text(text: str) -> str:
    """Normalize unicode ligatures and collapse whitespace."""
    normalized = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", normalized).strip()


def canonicalize_arxiv_id(arxiv_id: str) -> str:
    """Strip version suffix from arXiv ID (e.g. 2301.12345v3 -> 2301.12345)."""
    return re.sub(r"v\d+$", "", arxiv_id.strip())


def _get_element_text(element: ET.Element | None, tag: str, namespace: str = ARXIV_NS) -> str:
    """Extract text from a namespaced or unnamespaced child element."""
    if element is None:
        return ""
    child = element.find(f"{{{namespace}}}{tag}")
    if child is not None and child.text:
        return child.text
    for el in element:
        el_tag = el.tag.split("}")[-1]
        if el_tag == tag and el.text:
            return el.text
    return ""


def _parse_records_from_xml(
    xml_content: bytes,
) -> tuple[list[tuple[str, str, str, datetime.date, str, tuple[str, ...]]], str | None, str | None]:
    """Parse OAI-PMH XML response into raw records tuple, resumptionToken, and error code.

    Returns:
        List of (raw_id, raw_title, raw_abstract, submitted_at, primary_cat, categories)
    """
    root = ET.fromstring(xml_content)

    # Check for OAI errors
    error_el = root.find(f".//{{{OAI_NS}}}error")
    if error_el is None:
        for el in root.iter():
            if el.tag.split("}")[-1] == "error":
                error_el = el
                break
    error_code: str | None = None
    if error_el is not None:
        error_code = error_el.get("code")

    records: list[tuple[str, str, str, datetime.date, str, tuple[str, ...]]] = []
    record_elements = root.findall(f".//{{{OAI_NS}}}record")
    if not record_elements:
        record_elements = [el for el in root.iter() if el.tag.split("}")[-1] == "record"]

    for record_el in record_elements:
        header_el = record_el.find(f"{{{OAI_NS}}}header")
        if header_el is None:
            for el in record_el:
                if el.tag.split("}")[-1] == "header":
                    header_el = el
                    break
        if header_el is not None and header_el.get("status") == "deleted":
            continue

        arxiv_el = record_el.find(f".//{{{ARXIV_NS}}}arXiv")
        if arxiv_el is None:
            for el in record_el.iter():
                if el.tag.split("}")[-1] == "arXiv":
                    arxiv_el = el
                    break
        if arxiv_el is None:
            continue

        raw_id = _get_element_text(arxiv_el, "id").strip()
        if not raw_id:
            continue

        raw_title = _get_element_text(arxiv_el, "title")
        raw_abstract = _get_element_text(arxiv_el, "abstract")
        created_str = _get_element_text(arxiv_el, "created").strip()

        submitted_at: datetime.date
        if created_str:
            try:
                submitted_at = datetime.date.fromisoformat(created_str[:10])
            except ValueError:
                submitted_at = datetime.date.today()
        else:
            datestamp = _get_element_text(header_el, "datestamp", namespace=OAI_NS).strip()
            try:
                submitted_at = datetime.date.fromisoformat(datestamp[:10])
            except ValueError:
                submitted_at = datetime.date.today()

        categories_str = _get_element_text(arxiv_el, "categories").strip()
        cats = tuple(categories_str.split())
        primary_category = cats[0] if cats else ""

        records.append((raw_id, raw_title, raw_abstract, submitted_at, primary_category, cats))

    token_el = root.find(f".//{{{OAI_NS}}}resumptionToken")
    if token_el is None:
        for el in root.iter():
            if el.tag.split("}")[-1] == "resumptionToken":
                token_el = el
                break
    resumption_token: str | None = None
    if token_el is not None and token_el.text and token_el.text.strip():
        resumption_token = token_el.text.strip()

    return records, resumption_token, error_code


class ArxivCollector:
    """
    Harvests arXiv metadata via OAI-PMH with checkpointing, caching, deduplication,
    and granular execution steps for visualization in terminal and Airflow.
    """

    def __init__(self, config: DataConfig) -> None:
        self.config = config
        self.min_request_interval: float = 1.0
        self.last_request_time: float = 0.0

    def _rate_limit(self) -> None:
        """Enforce rate-limiting interval between consecutive OAI-PMH requests."""
        elapsed = time.monotonic() - self.last_request_time
        if elapsed < self.min_request_interval:
            time.sleep(self.min_request_interval - elapsed)
        self.last_request_time = time.monotonic()

    def _fetch_page(self, resumption_token: str | None) -> bytes:
        """Fetch an XML page from the OAI-PMH endpoint with retries and rate limiting."""
        if resumption_token is None:
            params = {"verb": "ListRecords", "metadataPrefix": "arXiv"}
        else:
            params = {"verb": "ListRecords", "resumptionToken": resumption_token}

        url = f"{self.config.metadata_url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "arxiv-mrl/0.1.0 (academic research; OAI-PMH harvesting)"},
        )

        max_retries = 5
        for attempt in range(max_retries):
            self._rate_limit()
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return bytes(resp.read())
            except urllib.error.HTTPError as exc:
                if exc.code == 503:
                    retry_after = exc.headers.get("Retry-After")
                    delay = (
                        int(retry_after)
                        if retry_after and retry_after.isdigit()
                        else (5 * (attempt + 1))
                    )
                    logger.warning("HTTP 503 from arXiv OAI; waiting %d seconds...", delay)
                    time.sleep(delay)
                    continue
                logger.error("HTTP %d error fetching %s: %s", exc.code, url, exc.reason)
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                logger.warning("Network error on attempt %d: %s", attempt + 1, exc)
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 * (attempt + 1))

        raise RuntimeError(f"Failed to fetch OAI page after {max_retries} attempts.")

    def harvest(self, root: Path, target_papers: int | None = None) -> list[Path]:
        """Step 1: Harvest raw XML pages via OAI-PMH and store them in data/raw/pages/."""
        target = target_papers or self.config.target_papers
        raw_dir = root / self.config.raw_dir
        pages_dir = raw_dir / "pages"
        token_path = raw_dir / "resumption_token.txt"
        records_dir = raw_dir / "records"

        pages_dir.mkdir(parents=True, exist_ok=True)
        records_dir.mkdir(parents=True, exist_ok=True)

        existing_records_count = (
            len(list(records_dir.glob("**/*.json"))) if records_dir.exists() else 0
        )
        if existing_records_count >= target:
            logger.info("Target records (%d) already reached. Skipping harvest.", target)
            return sorted(pages_dir.glob("*.xml"))

        resumption_token: str | None = None
        if token_path.exists():
            checkpointed_tok = token_path.read_text(encoding="utf-8").strip()
            if checkpointed_tok:
                resumption_token = checkpointed_tok
                logger.info("Resuming harvest from token: %s", resumption_token)

        saved_pages: list[Path] = []
        estimated_harvested = existing_records_count

        logger.info("[Step 1: Harvest] Pulling XML pages from %s (target: %d)", self.config.metadata_url, target)
        has_more = True
        while has_more and estimated_harvested < target:
            xml_bytes = self._fetch_page(resumption_token)
            content_md5 = hashlib.md5(xml_bytes).hexdigest()
            page_file = pages_dir / f"{content_md5}.xml"
            if not page_file.exists():
                page_file.write_bytes(xml_bytes)
            saved_pages.append(page_file)

            raw_records, next_token, error_code = _parse_records_from_xml(xml_bytes)
            if error_code == "badResumptionToken":
                logger.warning("Bad resumption token received. Restarting from beginning.")
                if token_path.exists():
                    token_path.unlink()
                resumption_token = None
                continue
            if error_code:
                raise RuntimeError(f"OAI-PMH response returned error: {error_code}")

            estimated_harvested += len(raw_records)
            logger.info("Fetched page %s (%d records parsed, total ~%d)", page_file.name, len(raw_records), estimated_harvested)

            if next_token:
                resumption_token = next_token
                token_path.write_text(resumption_token, encoding="utf-8")
            else:
                resumption_token = None
                if token_path.exists():
                    token_path.unlink()
                has_more = False

        logger.info("[Step 1: Harvest] Complete. Cached pages: %d", len(list(pages_dir.glob("*.xml"))))
        return sorted(pages_dir.glob("*.xml"))

    def extract_and_clean(self, root: Path, target_papers: int | None = None) -> int:
        """
        Step 2: Parse raw XML, apply NFKC ligature cleaning and whitespace collapsing,
        and save canonical records to data/raw/records/<id>.json with visual inspection logs.
        """
        target = target_papers or self.config.target_papers
        raw_dir = root / self.config.raw_dir
        pages_dir = raw_dir / "pages"
        records_dir = raw_dir / "records"
        records_dir.mkdir(parents=True, exist_ok=True)

        pages = sorted(pages_dir.glob("*.xml"))
        if not pages:
            pages = self.harvest(root, target)

        logger.info("[Step 2: Clean & Extract] Processing %d cached XML pages (target: %d)", len(pages), target)
        existing_canonical_ids: set[str] = set()
        for p in records_dir.glob("**/*.json"):
            existing_canonical_ids.add(p.stem)

        cleaned_count = len(existing_canonical_ids)
        visual_samples: list[dict[str, Any]] = []

        with tqdm(total=target, initial=cleaned_count, desc="Cleaning & Extracting records") as pbar:
            for page_path in pages:
                if cleaned_count >= target:
                    break
                xml_bytes = page_path.read_bytes()
                records, _, _ = _parse_records_from_xml(xml_bytes)

                for raw_id, raw_title, raw_abstract, submitted_at, primary_cat, cats in records:
                    if cleaned_count >= target:
                        break

                    canonical_id = canonicalize_arxiv_id(raw_id)
                    record_file = records_dir / f"{canonical_id}.json"

                    if record_file.exists() or canonical_id in existing_canonical_ids:
                        existing_canonical_ids.add(canonical_id)
                        continue

                    title = clean_text(raw_title)
                    abstract = clean_text(raw_abstract)

                    has_ligatures = unicodedata.normalize("NFKC", raw_title) != raw_title or unicodedata.normalize("NFKC", raw_abstract) != raw_abstract

                    if len(visual_samples) < 5:
                        visual_samples.append({
                            "raw_id": raw_id,
                            "canonical_id": canonical_id,
                            "raw_title": raw_title.strip(),
                            "clean_title": title,
                            "has_ligatures": has_ligatures,
                            "raw_abstract": raw_abstract.strip()[:80],
                            "clean_abstract": abstract[:80],
                            "primary_category": primary_cat,
                            "submitted_at": submitted_at.isoformat(),
                        })

                    paper = PaperRecord(
                        arxiv_id=raw_id,
                        title=title,
                        abstract=abstract,
                        submitted_at=submitted_at,
                        primary_category=primary_cat,
                        categories=cats,
                    )

                    record_file.parent.mkdir(parents=True, exist_ok=True)
                    record_data = dataclasses.asdict(paper)
                    record_data["submitted_at"] = paper.submitted_at.isoformat()
                    record_file.write_text(json.dumps(record_data, indent=2), encoding="utf-8")

                    existing_canonical_ids.add(canonical_id)
                    cleaned_count += 1
                    pbar.update(1)

        if visual_samples:
            separator = "=" * 80
            logger.info("\n%s\n[Visual Data Inspection] Sample Normalization & Extraction Diffs:\n%s", separator, separator)
            for i, s in enumerate(visual_samples, 1):
                logger.info(
                    "Sample #%d: arXiv ID [%s] -> Canonical [%s] | Date: %s | Primary: %s\n"
                    "  [Title Before]  %r\n"
                    "  [Title After]   %r\n"
                    "  [Ligatures]     %s\n"
                    "  [Abstract Pre]  %r...\n"
                    "  [Abstract Post] %r...",
                    i,
                    s["raw_id"],
                    s["canonical_id"],
                    s["submitted_at"],
                    s["primary_category"],
                    s["raw_title"][:60],
                    s["clean_title"][:60],
                    "Detected and normalized" if s["has_ligatures"] else "None",
                    s["raw_abstract"][:60],
                    s["clean_abstract"][:60],
                )
            logger.info("%s\n", separator)

        logger.info("[Step 2: Clean & Extract] Complete. Total cleaned records on disk: %d", cleaned_count)
        return cleaned_count

    def build_manifest(self, root: Path, target_papers: int | None = None) -> Path:
        """Step 3: Index all cleaned records into data/raw/manifest.jsonl and provenance.json."""
        target = target_papers or self.config.target_papers
        raw_dir = root / self.config.raw_dir
        records_dir = raw_dir / "records"
        manifest_path = raw_dir / "manifest.jsonl"
        provenance_path = raw_dir / "provenance.json"

        logger.info("[Step 3: Build Manifest] Indexing records into %s", manifest_path)
        existing_ids: set[str] = set()
        manifest_records: list[dict[str, Any]] = []

        if manifest_path.exists():
            with manifest_path.open("r", encoding="utf-8") as mf:
                for line in mf:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                        raw_id = entry.get("arxiv_id", "")
                        if raw_id:
                            existing_ids.add(canonicalize_arxiv_id(raw_id))
                            manifest_records.append(entry)
                    except json.JSONDecodeError:
                        continue

        new_entries = 0
        if records_dir.exists():
            for record_file in sorted(records_dir.glob("**/*.json")):
                if len(manifest_records) >= target:
                    break
                canonical_id = record_file.stem
                if canonical_id in existing_ids:
                    continue
                try:
                    record_data = json.loads(record_file.read_text(encoding="utf-8"))
                    manifest_entry = {
                        "arxiv_id": record_data["arxiv_id"],
                        "primary_category": record_data["primary_category"],
                        "categories": record_data["categories"],
                        "title": record_data["title"],
                        "abstract": record_data["abstract"],
                        "submitted_at": record_data["submitted_at"],
                        "raw_file": str(record_file.relative_to(root)),
                    }
                    manifest_records.append(manifest_entry)
                    existing_ids.add(canonical_id)
                    new_entries += 1
                except (json.JSONDecodeError, KeyError) as exc:
                    logger.warning("Skipping corrupted record file %s: %s", record_file, exc)

        with manifest_path.open("w", encoding="utf-8") as mf:
            for entry in manifest_records:
                mf.write(json.dumps(entry) + "\n")

        total_records = len(manifest_records)
        self._write_provenance(provenance_path, total_records)

        top_cats = Counter(e.get("primary_category", "") for e in manifest_records).most_common(5)
        logger.info(
            "[Step 3: Build Manifest] Written %d records (%d newly added).\n  Top Categories: %s",
            total_records,
            new_entries,
            ", ".join(f"{cat}: {count}" for cat, count in top_cats),
        )
        return manifest_path

    def collect(self, root: Path, target_papers: int | None = None, step: str = "all") -> Path:
        """
        Run metadata acquisition: either a specific step ('harvest', 'clean', 'manifest') or the entire pipeline ('all').
        """
        log_file = get_timestamped_log_file(root, "collect")
        configure_logging(log_file=log_file)

        raw_dir = root / self.config.raw_dir
        manifest_path = raw_dir / "manifest.jsonl"
        target = target_papers or self.config.target_papers

        logger.info("Executing collect stage (step=%s, target_papers=%d)", step, target)

        if step == "harvest":
            self.harvest(root, target)
            return manifest_path
        elif step == "clean":
            self.extract_and_clean(root, target)
            return manifest_path
        elif step == "manifest":
            return self.build_manifest(root, target)
        elif step == "all":
            self.harvest(root, target)
            self.extract_and_clean(root, target)
            return self.build_manifest(root, target)
        else:
            raise ValueError(f"Unknown collection step: {step!r}")

    def _write_provenance(self, provenance_path: Path, total_records: int) -> None:
        """Write provenance metadata to data/raw/provenance.json."""
        provenance = {
            "source": self.config.source,
            "metadata_url": self.config.metadata_url,
            "fetched_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "total_records": total_records,
        }
        provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
