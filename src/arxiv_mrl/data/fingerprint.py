"""Content-addressed artifact fingerprinting (A3).

Every derived artifact lives under a directory keyed by the fingerprint of its
inputs.  A stage skips only when the output ``meta.json`` exists **and** the
fingerprint stored in it matches the current fingerprint.

Usage::

    fp = fingerprint([raw_manifest_path], config.data)
    stage_dir = root / "artifacts" / fp / "processed"
    if not artifact_exists(stage_dir, fp):
        # ... run stage ...
        write_meta(stage_dir, fp, config=config, git_sha=get_git_sha(root), ...)

API
---
``fingerprint(inputs, config)``         → hex string (40 chars, sha1-style but sha256)
``artifact_exists(stage_dir, fp)``      → bool
``write_meta(stage_dir, fp, **kwargs)`` → None
``read_meta(stage_dir)``                → dict
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


# Internal helpers

def _sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's contents."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_config(config: Any) -> str:  # noqa: ANN401
    """Return a stable, canonical JSON string for a (possibly nested) dataclass config."""
    if dataclasses.is_dataclass(config) and not isinstance(config, type):
        d: dict[str, Any] = {}
        for f in dataclasses.fields(config):
            val = getattr(config, f.name)
            d[f.name] = _canonical_config(val)
        return json.dumps(d, sort_keys=True)
    if isinstance(config, (list, tuple)):
        return json.dumps([_canonical_config(v) for v in config], sort_keys=True)
    if isinstance(config, dict):
        return json.dumps(
            {k: _canonical_config(v) for k, v in sorted(config.items())}, sort_keys=True
        )
    return json.dumps(config, sort_keys=True)


# Public API

def fingerprint(inputs: list[Path], config: Any) -> str:  # noqa: ANN401
    """Compute a fingerprint from input file hashes + canonical config JSON.

    The fingerprint is a 16-character prefix of the SHA-256 hex digest
    (collision-resistant for our scale; expand to 32 chars if needed).

    Args:
        inputs: Paths to files that feed into this stage.  Non-existent files
            contribute a sentinel hash so the fingerprint changes when an input
            disappears.
        config: Any dataclass (or nested dataclasses) whose fields capture all
            tunable knobs for the stage.  Unknown types are JSON-serialised.

    Returns:
        16-character hex string.
    """
    h = hashlib.sha256()
    for path in sorted(inputs):
        path_bytes = str(path).encode()
        h.update(path_bytes)
        if path.exists():
            h.update(_sha256_file(path).encode())
        else:
            h.update(b"<missing>")
    h.update(_canonical_config(config).encode())
    return h.hexdigest()[:16]


def artifact_exists(stage_dir: Path, expected_fp: str) -> bool:
    """Return True iff ``stage_dir/meta.json`` exists and fingerprint matches.

    This is the idempotency check: re-running a stage with identical inputs is
    a no-op (P7 fix).
    """
    meta_path = stage_dir / "meta.json"
    if not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return str(meta.get("fingerprint", "")) == expected_fp
    except (json.JSONDecodeError, OSError):
        return False


def write_meta(
    stage_dir: Path,
    fp: str,
    *,
    git_sha: str | None = None,
    config: Any = None,  # noqa: ANN401
    extra: dict[str, Any] | None = None,
) -> None:
    """Write ``stage_dir/meta.json`` with the fingerprint and provenance info.

    Args:
        stage_dir: Directory where the stage's outputs live.
        fp: Fingerprint string (from :func:`fingerprint`).
        git_sha: Current repository git SHA (if available).
        config: Config dataclass for the stage (serialised for traceability).
        extra: Any additional key-value pairs to include in the meta file.
    """
    stage_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "fingerprint": fp,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    if git_sha is not None:
        meta["git_sha"] = git_sha
    if config is not None:
        meta["config"] = json.loads(_canonical_config(config))
    if extra:
        meta.update(extra)
    (stage_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def read_meta(stage_dir: Path) -> dict[str, Any]:
    """Read and return the meta.json dict for *stage_dir*, or {} if absent."""
    meta_path = stage_dir / "meta.json"
    if not meta_path.exists():
        return {}
    try:
        return dict(json.loads(meta_path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, OSError):
        return {}


def get_git_sha(root: Path) -> str | None:
    """Return the current HEAD git SHA, or None if git is unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=root,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass
    return None
