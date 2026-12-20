"""Encoder training DAG: trains neural representation encoders.

DAG id: arxiv_encoder_training
Scheduling: data-aware schedule on Asset("arxiv://processed_dataset")
Tasks:
  - resolve_experiments: turns `params.experiments` into one train command per experiment
  - train: one mapped task per experiment, e.g. baseline (fixed 512-d encoder), mrl (Matryoshka),
    hierarchical (hierarchical loss), hierarchy_mrl (Matryoshka with hierarchical loss), and the
    `<experiment>_transformer` variants (RoPE Transformer encoder)
Emits: Asset("arxiv://encoder_checkpoints")
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.python import ShortCircuitOperator
from airflow.sdk import DAG, Asset, Param, task

ROOT = Path(__file__).resolve().parents[1]

processed_dataset = Asset("arxiv://processed_dataset")
encoder_checkpoints = Asset("arxiv://encoder_checkpoints")

BIGRU_EXPERIMENTS = ("baseline", "mrl", "hierarchical", "hierarchy_mrl")
EXPERIMENTS = BIGRU_EXPERIMENTS + tuple(f"{e}_transformer" for e in BIGRU_EXPERIMENTS)
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def _available_experiments() -> list[str]:
    """Experiment names with a ``configs/experiments/<name>.yaml`` file."""
    found = sorted(p.stem for p in (ROOT / "configs" / "experiments").glob("*.yaml"))
    return found or list(EXPERIMENTS)


def _emit_enabled(params: dict[str, object], dag_run: object = None) -> bool:
    """Gate for the asset-emitting task: false when an orchestrator drives the next stage.

    The run conf wins over the param default, so this works whether or not Airflow merges
    ``dag_run.conf`` into ``params``.
    """
    conf = getattr(dag_run, "conf", None) or {}
    return bool(conf.get("emit_asset", params.get("emit_asset", True)))


with DAG(
    dag_id="arxiv_encoder_training",
    description="Train representation learning encoders on processed dataset",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    schedule=[processed_dataset],
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1},
    params={
        "experiments": Param(
            list(EXPERIMENTS),
            type="array",
            items={"type": "string", "enum": _available_experiments()},
            description="Experiments to train (configs/experiments/<name>.yaml).",
        ),
        "emit_asset": Param(
            True,
            type="boolean",
            description=(
                "Emit the downstream Asset on success (the default chains the next DAG). "
                "arxiv_full_pipeline sets this to false because it triggers the next stage itself."
            ),
        ),
    },
    tags=["arxiv", "training", "mrl", "encoders"],
) as dag:

    @task
    def resolve_experiments(params: dict[str, object], dag_run: object = None) -> list[str]:
        """One train command per selected experiment; the run conf wins over the param default."""
        conf = getattr(dag_run, "conf", None) or {}
        selected = conf.get("experiments") or params.get("experiments") or EXPERIMENTS
        if isinstance(selected, str) or not all(
            isinstance(e, str) and _NAME.fullmatch(e) for e in selected
        ):
            raise ValueError(f"Invalid experiments: {selected!r}")
        return [
            f'uv run --locked arxiv-mrl train --experiment "{e}"' for e in dict.fromkeys(selected)
        ]

    train = BashOperator.partial(
        task_id="train",
        cwd=str(ROOT),
        doc_md="Train a representation learning encoder for one experiment (mapped per name).",
    ).expand(bash_command=resolve_experiments())

    gate_emit = ShortCircuitOperator(
        task_id="gate_emit_asset",
        python_callable=_emit_enabled,
        doc_md="Skips the asset emission when `params.emit_asset` is false (orchestrated run).",
    )

    emit_checkpoints = BashOperator(
        task_id="emit_checkpoints_asset",
        bash_command="echo 'encoder_checkpoints ready'",
        cwd=str(ROOT),
        outlets=[encoder_checkpoints],
        doc_md="Emits the `encoder_checkpoints` Asset triggering downstream benchmark evaluation.",
    )

    train >> gate_emit >> emit_checkpoints
