"""Generate versioned data/interim/taxonomy.json from official arXiv taxonomy page."""

import argparse
import datetime
import json
import re
import sys
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from arxiv_mrl.data.taxonomy import Taxonomy, TaxonomyNode

TAXONOMY_URL = "https://arxiv.org/category_taxonomy"


class TaxonomyHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.current_group: str | None = None
        self.current_archive: str | None = None
        self.cur_tag: str | None = None
        self.buf: list[str] = []

        self.groups: list[str] = []
        self.archives: dict[str, str] = {}
        self.categories: dict[str, tuple[str, str | None]] = {}
        self.aliases: list[dict[str, str]] = []
        self.retired: list[dict[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_dict = dict(attrs)
        if tag == "h2" and "accordion-head" in attrs_dict.get("class", ""):
            head_id = attrs_dict.get("id", "")
            if head_id.startswith("accordion-head-grp_"):
                self.current_group = "g:" + head_id.replace("accordion-head-grp_", "")
                self.current_archive = None
                if self.current_group not in self.groups:
                    self.groups.append(self.current_group)
        elif tag in ("h3", "h4", "p"):
            if self.cur_tag is None:
                self.cur_tag = tag
                self.buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag == self.cur_tag:
            text = " ".join("".join(self.buf).split())
            if tag == "h3" and self.current_group:
                m = re.search(r"\(([^)]+)\)", text)
                if m:
                    arch_id = m.group(1).strip()
                    self.current_archive = arch_id
                    self.archives[arch_id] = self.current_group
            elif tag == "h4" and self.current_group:
                m = re.match(r"^([A-Za-z0-9._-]+)\s*\((.*?)\)", text)
                if m:
                    cat_id = m.group(1).strip()
                    self.categories[cat_id] = (self.current_group, self.current_archive)
                else:
                    parts = text.split()
                    if parts:
                        self.categories[parts[0]] = (self.current_group, self.current_archive)
            elif tag == "p":
                m = re.match(r"([A-Za-z0-9._-]+)\s+is an alias for\s+([A-Za-z0-9._-]+)", text)
                if m:
                    from_id = m.group(1).strip()
                    to_id = m.group(2).rstrip(".").strip()
                    self.aliases.append({"from": from_id, "to": to_id})
            self.cur_tag = None
            self.buf = []

    def handle_data(self, data: str) -> None:
        if self.cur_tag:
            self.buf.append(data)


def parse_taxonomy_html(html: str) -> dict[str, object]:
    parser = TaxonomyHTMLParser()
    parser.feed(html)

    alias_from_set = {a["from"] for a in parser.aliases}
    coinciding_archives = {arch_id for arch_id in parser.archives if arch_id in parser.categories}

    nodes: list[dict[str, str | None]] = []

    # Groups
    for grp in parser.groups:
        nodes.append({"id": grp, "level": "group", "parent": None})

    # Non-coinciding archives
    for arch_id, grp in parser.archives.items():
        if arch_id not in coinciding_archives:
            nodes.append({"id": f"a:{arch_id}", "level": "archive", "parent": grp})

    # Categories
    for cat_id, (grp, arch) in parser.categories.items():
        if cat_id in alias_from_set:
            continue
        if arch is None or arch in coinciding_archives:
            parent: str | None = grp
        else:
            parent = f"a:{arch}"
        nodes.append({"id": cat_id, "level": "category", "parent": parent})

    Taxonomy(TaxonomyNode(**node) for node in nodes)  # type: ignore[arg-type]

    return {
        "source": TAXONOMY_URL,
        "version": datetime.date.today().isoformat(),
        "nodes": nodes,
        "aliases": parser.aliases,
        "retired": parser.retired,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Create official arXiv taxonomy JSON artifact")
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("data/interim/taxonomy.json"),
        help="Target output path (default: data/interim/taxonomy.json)",
    )
    args = parser.parse_args()

    req = urllib.request.Request(TAXONOMY_URL, headers={"User-Agent": "arxiv-mrl/0.1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8")

    data = parse_taxonomy_html(html)
    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Generated valid taxonomy artifact with {len(data['nodes'])} nodes at {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
