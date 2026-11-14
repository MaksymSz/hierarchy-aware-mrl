"""Low-level category normalization helpers."""

from __future__ import annotations

from typing import Any

from arxiv_mrl.data.categories.maps import _BARE_ARCHIVES


def normalize_category(code: str, alias_map: dict[str, str], legacy_map: dict[str, str]) -> str:
    """Normalize a single category code.

    Order of precedence:
    1. Legacy archive mapping (e.g. ``alg-geom`` → ``math.AG``).
    2. Alias mapping (e.g. ``math.IT`` → ``cs.IT``).
    3. Return code unchanged.
    """
    code = code.strip()
    if code in legacy_map:
        return legacy_map[code]
    if code in alias_map:
        return alias_map[code]
    return code


def normalize_record_categories(
    record: dict[str, Any],
    alias_map: dict[str, str],
    legacy_map: dict[str, str],
) -> dict[str, Any]:
    """Normalize ``primary_category`` and ``categories`` in place (returns new dict)."""
    record = dict(record)
    primary = str(record.get("primary_category", ""))
    record["primary_category"] = normalize_category(primary, alias_map, legacy_map)

    cats_raw: tuple[str, ...] | list[str] = record.get("categories", ())
    normalized: list[str] = []
    seen: set[str] = set()
    for c in cats_raw:
        nc = normalize_category(str(c), alias_map, legacy_map)
        if nc and nc not in seen:
            normalized.append(nc)
            seen.add(nc)

    record["categories"] = tuple(normalized)
    secondary = [c for c in normalized if c != record["primary_category"]]
    record["secondary_categories"] = tuple(secondary)
    return record


def is_bare_archive(code: str) -> bool:
    """Return True if *code* is an un-subdivided archive label.

    These are labels like ``astro-ph`` (without a subcategory suffix like
    ``astro-ph.GA``) that were used before arXiv split the archive in 2009.
    """
    return code in _BARE_ARCHIVES
