"""Encoder training DAG: trains neural representation encoders.

DAG id: arxiv_encoder_training
Scheduling: data-aware schedule on Asset("arxiv://processed_dataset")
Tasks:
  - train_baseline: fixed 512-d encoder
  - train_mrl: Matryoshka representation learning (32..512)
  - train_hierarchical: fixed 512-d with hierarchical loss
  - train_hierarchy_mrl: Matryoshka with hierarchical loss
  - train_<experiment>_transformer: the same four with the RoPE Transformer encoder
Emits: Asset("arxiv://encoder_checkpoints")
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.python import ShortCircuitOperator
from airflow.sdk import DAG, Asset, Param

ROOT = Path(__file__).resolve().parents[1]

processed_dataset = Asset("arxiv://processed_dataset")
encoder_checkpoints = Asset("arxiv://encoder_checkpoints")

BIGRU_EXPERIMENTS = ("baseline", "mrl", "hierarchical", "hierarchy_mrl")
EXPERIMENTS = BIGRU_EXPERIMENTS + tuple(f"{e}_transformer" for e in BIGRU_EXPERIMENTS)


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
    training_tasks: list[BashOperator] = []

    for exp in EXPERIMENTS:
        t_train = BashOperator(
            task_id=f"train_{exp}",
            bash_command=f'uv run --locked arxiv-mrl train --experiment "{exp}"',
            cwd=str(ROOT),
            doc_md=f"Train representation learning encoder for experiment: {exp}",
        )
        training_tasks.append(t_train)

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

    training_tasks >> gate_emit >> emit_checkpoints
