"""Pandera schema definitions for raw/processed manifests.

Falls back to no-op validation (``_HAS_PANDERA = False``) if pandera isn't
installed, so the plain-dict checks in :mod:`.checks` still work standalone.
"""

from __future__ import annotations

from typing import Any

try:
    try:
        import pandera.pandas as pa
    except (ImportError, AttributeError):
        import pandera as pa  # type: ignore[no-redef]

    _HAS_PANDERA = True
except ImportError:  # pragma: no cover
    _HAS_PANDERA = False

if _HAS_PANDERA:
    RAW_SCHEMA = pa.DataFrameSchema(
        columns={
            "arxiv_id": pa.Column(str, nullable=False),
            "title": pa.Column(str, nullable=False),
            "abstract": pa.Column(str, nullable=False),
            "submitted_at": pa.Column(pa.DateTime, nullable=False, coerce=True),
            "primary_category": pa.Column(
                str,
                nullable=False,
                checks=pa.Check(lambda s: s.str.len() > 0, element_wise=False,
                                error="primary_category must not be empty"),
            ),
        },
        strict=False,
        name="raw_manifest",
    )

    PROCESSED_SCHEMA = pa.DataFrameSchema(
        columns={
            "arxiv_id": pa.Column(str, nullable=False, unique=True),
            "title": pa.Column(str, nullable=False),
            "abstract": pa.Column(str, nullable=False),
            "submitted_at": pa.Column(pa.DateTime, nullable=False, coerce=True),
            "primary_category": pa.Column(str, nullable=False),
            "split": pa.Column(
                str,
                nullable=False,
                checks=pa.Check.isin(["train", "val", "test"]),
            ),
        },
        strict=False,
        name="processed_manifest",
    )
else:
    RAW_SCHEMA = None  # type: ignore[assignment]
    PROCESSED_SCHEMA = None  # type: ignore[assignment]


def validate_with_schema(
    records: list[dict[str, Any]], schema: Any, stage: str
) -> list[str]:
    """Run a pandera schema on *records*; return error strings."""
    if not _HAS_PANDERA or schema is None:
        return []
    try:
        import pandas as pd  # noqa: PLC0415

        df = pd.DataFrame(records)
        schema.validate(df, lazy=True)
        return []
    except Exception as exc:
        return [f"Pandera schema validation ({stage}): {exc}"]
