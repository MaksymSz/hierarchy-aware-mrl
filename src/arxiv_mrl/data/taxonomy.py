"""Explicit parent links; no inference from category spelling or fixed path depth."""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class TaxonomyNode:
    id: str
    level: Literal["group", "archive", "category"]
    parent: str | None


class Taxonomy:
    """Validated taxonomy tree/forest. Group/archive IDs should be namespaced.

    A category can be directly under a group or under an archive. A source in
    which archive and category coincide should not introduce a duplicate node.
    This utility does not supply or claim to contain the official arXiv mapping.
    """

    def __init__(self, nodes: Iterable[TaxonomyNode]) -> None:
        self._nodes: dict[str, TaxonomyNode] = {}
        for node in nodes:
            if not isinstance(node.id, str) or not node.id or node.id in self._nodes:
                raise ValueError(f"Empty or duplicate taxonomy ID: {node.id!r}")
            if node.level not in ("group", "archive", "category"):
                raise ValueError(f"Unknown taxonomy level: {node.level}")
            if node.parent is not None and not isinstance(node.parent, str):
                raise ValueError(f"Invalid parent ID for {node.id}")
            self._nodes[node.id] = node
        if not self._nodes:
            raise ValueError("Taxonomy cannot be empty")
        for node in self._nodes.values():
            if node.level == "group":
                if node.parent is not None:
                    raise ValueError("Groups must be roots")
            else:
                if node.parent not in self._nodes:
                    raise ValueError(f"Missing parent for {node.id}")
                parent = self._nodes[node.parent]
                allowed = ("group",) if node.level == "archive" else ("group", "archive")
                if parent.level not in allowed:
                    raise ValueError(f"Invalid parent level for {node.id}")

    def path(self, category: str) -> tuple[str, ...]:
        node = self._nodes[category]
        if node.level != "category":
            raise ValueError(f"Not a category: {category}")
        path = [node.id]
        while node.parent is not None:
            node = self._nodes[node.parent]
            path.append(node.id)
        return tuple(reversed(path))

    @property
    def categories(self) -> set[str]:
        """Return the set of all category node IDs."""
        return {node.id for node in self._nodes.values() if node.level == "category"}


    def with_synthetic_other(self) -> "Taxonomy":
        """Add the ``<archive>.other`` buckets the rare-class ``merge_to_parent`` policy creates.

        Each bucket becomes a category beside its siblings, so it shares their parent. Use this
        wherever processed labels are consumed; the raw taxonomy stays the source of truth for
        which categories are valid input.
        """
        extra: dict[str, TaxonomyNode] = {}
        for node in self._nodes.values():
            if node.level != "category" or "." not in node.id:
                continue
            synthetic = f"{node.id.rsplit('.', 1)[0]}.other"
            if synthetic not in self._nodes and synthetic not in extra:
                extra[synthetic] = TaxonomyNode(synthetic, "category", node.parent)
        return Taxonomy([*self._nodes.values(), *extra.values()])

    def with_archive_labels(self, labels: Iterable[str]) -> "Taxonomy":
        """Make bare archive names (e.g. ``astro-ph``) usable as categories."""
        extra: list[TaxonomyNode] = []
        for label in labels:
            if label in self._nodes:
                continue
            archive = self._nodes.get(f"a:{label}")
            if archive is None or archive.parent is None:
                raise ValueError(f"Label {label!r} is neither a taxonomy category nor an archive")
            extra.append(TaxonomyNode(label, "category", archive.parent))
        return Taxonomy([*self._nodes.values(), *extra])

    @classmethod
    def from_json(cls, path: Path) -> "Taxonomy":
        """Read {source, version, nodes:[{id, level, parent}]} taxonomy artifact."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not raw.get("source") or not raw.get("version"):
            raise ValueError("Taxonomy artifact requires source and version provenance")
        if not isinstance(raw.get("nodes"), list):
            raise ValueError("Taxonomy nodes must be a list")
        try:
            return cls(TaxonomyNode(**node) for node in raw["nodes"])
        except TypeError as exc:
            raise ValueError("Malformed taxonomy node") from exc
