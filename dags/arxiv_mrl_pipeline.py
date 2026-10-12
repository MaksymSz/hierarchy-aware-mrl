"""Manual research DAG. Parsing does not download data, import torch or train anything."""

from datetime import UTC, datetime
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

ROOT = Path(__file__).resolve().parents[1]

with DAG(
    dag_id="arxiv_mrl_research",
    description="Collect -> preprocess -> train -> evaluate via the shared Make targets",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 0},
    params={"experiment": Param("baseline", type="string", pattern="^[A-Za-z0-9][A-Za-z0-9_-]*$")},
    tags=["arxiv", "research", "mrl"],
) as dag:
    tasks = [
        BashOperator(
            task_id=stage,
            bash_command=f'make {stage} EXPERIMENT="$MRL_EXPERIMENT"',
            cwd=str(ROOT),
            env={"MRL_EXPERIMENT": "{{ params.experiment }}"},
            append_env=True,
            skip_on_exit_code=None,
        )
        for stage in ("collect", "preprocess", "train", "evaluate")
    ]
    for upstream, downstream in zip(tasks, tasks[1:], strict=False):
        upstream >> downstream
