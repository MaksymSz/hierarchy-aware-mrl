"""Manual research DAG with granular ingestion task group and dynamic limits."""

from datetime import UTC, datetime
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param, TaskGroup

ROOT = Path(__file__).resolve().parents[1]

with DAG(
    dag_id="arxiv_mrl_research",
    description="Collect (harvest -> clean -> manifest) -> preprocess -> train -> evaluate",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 0},
    params={
        "experiment": Param("baseline", type="string", pattern="^[A-Za-z0-9][A-Za-z0-9_-]*$"),
        "target_papers": Param(
            0,
            type="integer",
            description="Target number of papers to ingest (0 uses default from config)",
        ),
    },
    tags=["arxiv", "research", "mrl"],
) as dag:
    with TaskGroup(
        "ingestion_and_cleaning", tooltip="Harvest, clean, and index arXiv records"
    ) as ingestion_group:
        harvest_cmd = (
            'make collect STEP=harvest EXPERIMENT="$MRL_EXPERIMENT" '
            'TARGET_PAPERS="$MRL_TARGET_PAPERS"'
        )
        clean_cmd = (
            'make collect STEP=clean EXPERIMENT="$MRL_EXPERIMENT" '
            'TARGET_PAPERS="$MRL_TARGET_PAPERS"'
        )
        manifest_cmd = (
            'make collect STEP=manifest EXPERIMENT="$MRL_EXPERIMENT" '
            'TARGET_PAPERS="$MRL_TARGET_PAPERS"'
        )

        harvest = BashOperator(
            task_id="harvest_raw_pages",
            bash_command=harvest_cmd,
            cwd=str(ROOT),
            env={
                "MRL_EXPERIMENT": "{{ params.experiment }}",
                "MRL_TARGET_PAPERS": "{{ params.target_papers }}",
            },
            append_env=True,
            skip_on_exit_code=None,
        )
        clean = BashOperator(
            task_id="clean_and_extract",
            bash_command=clean_cmd,
            cwd=str(ROOT),
            env={
                "MRL_EXPERIMENT": "{{ params.experiment }}",
                "MRL_TARGET_PAPERS": "{{ params.target_papers }}",
            },
            append_env=True,
            skip_on_exit_code=None,
        )
        manifest = BashOperator(
            task_id="build_manifest",
            bash_command=manifest_cmd,
            cwd=str(ROOT),
            env={
                "MRL_EXPERIMENT": "{{ params.experiment }}",
                "MRL_TARGET_PAPERS": "{{ params.target_papers }}",
            },
            append_env=True,
            skip_on_exit_code=None,
        )
        harvest >> clean >> manifest

    downstream_stages = [
        BashOperator(
            task_id=stage,
            bash_command=f'make {stage} EXPERIMENT="$MRL_EXPERIMENT"',
            cwd=str(ROOT),
            env={"MRL_EXPERIMENT": "{{ params.experiment }}"},
            append_env=True,
            skip_on_exit_code=None,
        )
        for stage in ("preprocess", "train", "evaluate")
    ]

    ingestion_group >> downstream_stages[0]
    for upstream, downstream in zip(downstream_stages, downstream_stages[1:], strict=False):
        upstream >> downstream
