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
from arxiv_mrl.data.domains import resolve_set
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

    def _fetch_page(
        self,
        resumption_token: str | None,
        oai_set: str | None = None,
        from_date: str | None = None,
        until_date: str | None = None,
    ) -> bytes:
        """Fetch an XML page from the OAI-PMH endpoint with retries and rate limiting.

        Args:
            resumption_token: OAI-PMH resumption token from a previous response.
            oai_set: Optional OAI-PMH ``set`` parameter (e.g. ``"cs"`` or
                ``"cs:cs:LG"``).  Ignored once *resumption_token* is set
                because the server already bakes the set into the token.
            from_date: ISO-8601 date for the OAI-PMH ``from`` parameter
                (sent on the *first* page only).
            until_date: ISO-8601 date for the OAI-PMH ``until`` parameter
                (sent on the *first* page only).
        """
        if resumption_token is None:
            params: dict[str, str] = {"verb": "ListRecords", "metadataPrefix": "arXiv"}
            if oai_set:
                params["set"] = oai_set
            if from_date:
                params["from"] = from_date
            if until_date:
                params["until"] = until_date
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


    def harvest(
        self,
        root: Path,
        target_papers: int | None = None,
        domain: str | None = None,
    ) -> list[Path]:
        """Step 1: Harvest raw XML pages via OAI-PMH and store them in data/raw/pages/.

        Respects ``config.date_window`` (OAI ``from``/``until`` + post-filter on
        ``submitted_at``) and ``config.per_category_cap`` (reject a record once
        its primary category has been accepted *cap* times).  Accept/reject
        counts per reason are written to the domain provenance file.

        Args:
            root: Repository root directory.
            target_papers: Number of papers to harvest (overrides config).
            domain: Optional domain key (e.g. ``"cs"``, ``"math"``,
                ``"cs.LG"``).  When set, pages land in
                ``data/raw/pages/<domain>/`` so parallel domain jobs are
                isolated.  When ``None`` all domains are harvested.
        """
        target = target_papers or self.config.target_papers
        raw_dir = root / self.config.raw_dir

        domain_slug = _domain_slug(domain)
        pages_dir = raw_dir / "pages" / domain_slug
        token_path = raw_dir / f"resumption_token_{domain_slug}.txt"
        records_dir = raw_dir / "records" / domain_slug

        pages_dir.mkdir(parents=True, exist_ok=True)
        records_dir.mkdir(parents=True, exist_ok=True)

        existing_records_count = (
            len(list(records_dir.glob("**/*.json"))) if records_dir.exists() else 0
        )
        if existing_records_count >= target:
            logger.info(
                "[Domain=%s] Target records (%d) already reached. Skipping harvest.",
                domain_slug, target,
            )
            return sorted(pages_dir.glob("*.xml"))

        oai_set: str | None = resolve_set(domain) if domain else None

        from_date: str | None = None
        until_date: str | None = None
        if self.config.date_window is not None:
            from_date = self.config.date_window.from_date
            until_date = self.config.date_window.until_date

        per_cat_cap: int = self.config.per_category_cap  # 0 means no cap
        category_accept_counts: Counter[str] = Counter()

        reject_out_of_window: int = 0
        reject_cap: int = 0
        accept_count: int = existing_records_count

        resumption_token: str | None = None
        if token_path.exists():
            checkpointed_tok = token_path.read_text(encoding="utf-8").strip()
            if checkpointed_tok:
                resumption_token = checkpointed_tok
                logger.info(
                    "[Domain=%s] Resuming harvest from token: %s",
                    domain_slug, resumption_token,
                )

        saved_pages: list[Path] = []

        _from_dt: datetime.date | None = None
        _until_dt: datetime.date | None = None
        if from_date:
            _from_dt = datetime.date.fromisoformat(from_date)
        if until_date:
            _until_dt = datetime.date.fromisoformat(until_date)

        logger.info(
            "[Step 1: Harvest | Domain=%s] Pulling XML pages from %s (target: %d, set=%s, "
            "date_window=%s/%s, per_cat_cap=%d)",
            domain_slug, self.config.metadata_url, target, oai_set or "(all)",
            from_date or "*", until_date or "*", per_cat_cap,
        )
        has_more = True
        is_first_page = resumption_token is None
        while has_more and accept_count < target:
            xml_bytes = self._fetch_page(
                resumption_token,
                oai_set=oai_set,
                from_date=from_date if is_first_page else None,
                until_date=until_date if is_first_page else None,
            )
            is_first_page = False
            content_md5 = hashlib.md5(xml_bytes).hexdigest()
            page_file = pages_dir / f"{content_md5}.xml"
            if not page_file.exists():
                page_file.write_bytes(xml_bytes)
            saved_pages.append(page_file)

            raw_records, next_token, error_code = _parse_records_from_xml(xml_bytes)
            if error_code == "badResumptionToken":
                logger.warning(
                    "[Domain=%s] Bad resumption token. Restarting from beginning.",
                    domain_slug,
                )
                if token_path.exists():
                    token_path.unlink()
                resumption_token = None
                is_first_page = True
                continue
            if error_code:
                raise RuntimeError(f"OAI-PMH response returned error: {error_code}")

            page_accepted = 0
            for raw_id, raw_title, raw_abstract, submitted_at, primary_cat, cats in raw_records:
                if accept_count >= target:
                    break

                if _from_dt is not None and submitted_at < _from_dt:
                    reject_out_of_window += 1
                    continue
                if _until_dt is not None and submitted_at > _until_dt:
                    reject_out_of_window += 1
                    continue

                if per_cat_cap > 0 and category_accept_counts[primary_cat] >= per_cat_cap:
                    reject_cap += 1
                    continue

                category_accept_counts[primary_cat] += 1
                accept_count += 1
                page_accepted += 1

            logger.info(
                "[Domain=%s] Fetched page %s (%d records parsed, %d accepted, total ~%d)",
                domain_slug, page_file.name, len(raw_records), page_accepted, accept_count,
            )

            if next_token:
                resumption_token = next_token
                token_path.write_text(resumption_token, encoding="utf-8")
            else:
                resumption_token = None
                if token_path.exists():
                    token_path.unlink()
                has_more = False

        logger.info(
            "[Step 1: Harvest | Domain=%s] Complete. Cached pages: %d. "
            "Rejected (out-of-window): %d, Rejected (cap): %d",
            domain_slug, len(list(pages_dir.glob("*.xml"))),
            reject_out_of_window, reject_cap,
        )

        provenance_path = raw_dir / f"provenance_{domain_slug}.json"
        provenance: dict[str, Any] = {
            "source": self.config.source,
            "metadata_url": self.config.metadata_url,
            "domain": domain or "all",
            "fetched_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "target": target,
            "accepted": accept_count,
            "rejected_out_of_window": reject_out_of_window,
            "rejected_cap": reject_cap,
            "date_window": (
                {"from": from_date, "until": until_date} if from_date else None
            ),
            "per_category_cap": per_cat_cap,
            "category_accept_counts": dict(category_accept_counts.most_common(20)),
        }
        provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

        return sorted(pages_dir.glob("*.xml"))


    def extract_and_clean(
        self,
        root: Path,
        target_papers: int | None = None,
        domain: str | None = None,
    ) -> int:
        """
        Step 2: Parse raw XML, apply NFKC ligature cleaning and whitespace collapsing,
        and save canonical records to data/raw/records/<domain>/<id>.json.
        """
        target = target_papers or self.config.target_papers
        raw_dir = root / self.config.raw_dir

        domain_slug = _domain_slug(domain)
        pages_dir = raw_dir / "pages" / domain_slug
        records_dir = raw_dir / "records" / domain_slug
        records_dir.mkdir(parents=True, exist_ok=True)

        pages = sorted(pages_dir.glob("*.xml"))
        if not pages:
            pages = self.harvest(root, target, domain=domain)

        logger.info(
            "[Step 2: Clean & Extract | Domain=%s] Processing %d cached XML pages (target: %d)",
            domain_slug, len(pages), target,
        )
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

        logger.info(
            "[Step 2: Clean & Extract | Domain=%s] Complete. Total cleaned records on disk: %d",
            domain_slug, cleaned_count,
        )
        return cleaned_count

    def build_manifest(
        self,
        root: Path,
        target_papers: int | None = None,
        domain: str | None = None,
    ) -> Path:
        """Step 3: Index cleaned records for one domain into data/raw/manifest_<domain>.jsonl.

        When *domain* is ``None`` every record under ``data/raw/records/`` is
        indexed (legacy / single-domain usage).  Use :func:`merge_manifests`
        to combine per-domain manifests produced by parallel runs.
        """
        target = target_papers or self.config.target_papers
        raw_dir = root / self.config.raw_dir

        domain_slug = _domain_slug(domain)
        records_dir = raw_dir / "records" / domain_slug
        manifest_filename = f"manifest_{domain_slug}.jsonl" if domain else "manifest.jsonl"
        manifest_path = raw_dir / manifest_filename
        provenance_path = raw_dir / f"provenance_{domain_slug}.json"

        logger.info(
            "[Step 3: Build Manifest | Domain=%s] Indexing records into %s",
            domain_slug, manifest_path,
        )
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
                        "domain": domain_slug,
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
            "[Step 3: Build Manifest | Domain=%s] Written %d records (%d newly added).\n  Top Categories: %s",
            domain_slug,
            total_records,
            new_entries,
            ", ".join(f"{cat}: {count}" for cat, count in top_cats),
        )
        return manifest_path

    def collect(
        self,
        root: Path,
        target_papers: int | None = None,
        step: str = "all",
        domain: str | None = None,
    ) -> Path:
        """Run metadata acquisition for *one* domain (or all domains if *domain* is None).

        Args:
            root: Repository root.
            target_papers: Number of papers to collect (overrides config).
            step: Granular step – ``'harvest'``, ``'clean'``, ``'manifest'``,
                or ``'all'``.
            domain: Domain key (e.g. ``"cs"``).  When provided each step
                operates on domain-scoped subdirectories.
        """
        log_file = get_timestamped_log_file(root, "collect")
        configure_logging(log_file=log_file)

        raw_dir = root / self.config.raw_dir
        domain_slug = _domain_slug(domain)
        manifest_filename = f"manifest_{domain_slug}.jsonl" if domain else "manifest.jsonl"
        manifest_path = raw_dir / manifest_filename
        target = target_papers or self.config.target_papers

        logger.info(
            "Executing collect stage (step=%s, target_papers=%d, domain=%s)",
            step, target, domain_slug,
        )

        if step == "harvest":
            self.harvest(root, target, domain=domain)
            return manifest_path
        elif step == "clean":
            self.extract_and_clean(root, target, domain=domain)
            return manifest_path
        elif step == "manifest":
            return self.build_manifest(root, target, domain=domain)
        elif step == "all":
            self.harvest(root, target, domain=domain)
            self.extract_and_clean(root, target, domain=domain)
            return self.build_manifest(root, target, domain=domain)
        else:
            raise ValueError(f"Unknown collection step: {step!r}")

    def _write_provenance(self, provenance_path: Path, total_records: int) -> None:
        """Write provenance metadata to provenance_<domain>.json.

        Note: the per-domain provenance written during :meth:`harvest` already
        includes reject counters.  This method is used by :meth:`build_manifest`
        to record the final manifest count.
        """
        dw = self.config.date_window
        provenance = {
            "source": self.config.source,
            "metadata_url": self.config.metadata_url,
            "fetched_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "total_records": total_records,
            "date_window": (
                {"from": dw.from_date, "until": dw.until_date} if dw is not None else None
            ),
            "per_category_cap": self.config.per_category_cap,
        }
        provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")



def _domain_slug(domain: str | None) -> str:
    """Return a filesystem-safe slug for *domain* (``"all"`` when ``None``)."""
    if domain is None:
        return "all"
    return re.sub(r"[^A-Za-z0-9._-]", "_", domain)


def merge_manifests(
    config: DataConfig,
    root: Path,
    domains: list[str],
) -> Path:
    """Merge per-domain manifest files into a single ``data/raw/manifest.jsonl``.

    Deduplicates by canonical arXiv ID so papers that appear in multiple
    domain harvests are only written once.  Also writes a combined
    ``data/raw/provenance.json``.

    Args:
        config: Project data configuration.
        root: Repository root.
        domains: List of domain keys whose per-domain manifests should be
            merged.  Each must have a corresponding
            ``data/raw/manifest_<domain>.jsonl`` file.

    Returns:
        Path to the merged ``manifest.jsonl``.
    """
    raw_dir = root / config.raw_dir
    merged_path = raw_dir / "manifest.jsonl"
    provenance_path = raw_dir / "provenance.json"

    logger.info(
        "[Merge] Merging manifests for domains: %s -> %s",
        ", ".join(domains), merged_path,
    )

    seen_ids: set[str] = set()
    merged_records: list[dict[str, Any]] = []

    for domain in domains:
        domain_slug = _domain_slug(domain)
        manifest_filename = f"manifest_{domain_slug}.jsonl"
        manifest_path = raw_dir / manifest_filename
        if not manifest_path.exists():
            logger.warning("[Merge] Domain manifest not found, skipping: %s", manifest_path)
            continue
        with manifest_path.open("r", encoding="utf-8") as mf:
            for line in mf:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    raw_id = entry.get("arxiv_id", "")
                    if not raw_id:
                        continue
                    canonical_id = canonicalize_arxiv_id(raw_id)
                    if canonical_id in seen_ids:
                        continue
                    seen_ids.add(canonical_id)
                    merged_records.append(entry)
                except json.JSONDecodeError:
                    continue

    with merged_path.open("w", encoding="utf-8") as out:
        for entry in merged_records:
            out.write(json.dumps(entry) + "\n")

    total = len(merged_records)
    top_cats = Counter(e.get("primary_category", "") for e in merged_records).most_common(5)
    provenance: dict[str, Any] = {
        "source": config.source,
        "metadata_url": config.metadata_url,
        "domains": domains,
        "fetched_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_records": total,
        "top_categories": dict(top_cats),
    }
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    logger.info(
        "[Merge] Done. %d unique records from %d domain(s). Top cats: %s",
        total,
        len(domains),
        ", ".join(f"{c}: {n}" for c, n in top_cats),
    )
    return merged_path
