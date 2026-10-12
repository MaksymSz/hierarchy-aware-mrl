"""Explicit run initialization, never called by configuration validation."""

import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch
import yaml

from arxiv_mrl.utils.config import safe_name


def create_run(
    output_root: Path, name: str, config: dict[str, Any], *, run_id: str | None = None
) -> Path:
    """Create outputs/<experiment>/<UTC timestamp + suffix>/, refusing collisions."""
    identifier = run_id or f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:8]}"
    run = output_root / safe_name(name) / safe_name(identifier)
    snapshot = yaml.safe_dump(config, sort_keys=True)
    run.mkdir(parents=True, exist_ok=False)
    for folder in ("checkpoints", "logs", "results"):
        (run / folder).mkdir()
    (run / "config.yaml").write_text(snapshot, encoding="utf-8")
    (run / "environment.json").write_text(
        json.dumps(
            {
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "platform": platform.platform(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return run
