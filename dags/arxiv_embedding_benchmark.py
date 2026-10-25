"""Embedding benchmark DAG: executes representation & classifier grid evaluation.

DAG id: arxiv_embedding_benchmark
Scheduling: data-aware schedule on Asset("arxiv://encoder_checkpoints")
            or manually triggered for baseline evaluation.
Stages:
  1. plan_grid: resolves the embedder x dimension x classifier matrix
  2. generate_embeddings: generates vector representations
  3. evaluate_grid: fits classifiers across representations & nested dimensions
  4. aggregate_results: builds comparison matrix and long-format results.parquet
  5. statistical_significance: performs Friedman & Nemenyi critical-difference tests
  6. generate_report: renders markdown summary and visualization plots
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Asset, Param, TaskGroup

ROOT = Path(__file__).resolve().parents[1]

encoder_checkpoints = Asset("arxiv://encoder_checkpoints")

with DAG(
    dag_id="arxiv_embedding_benchmark",
    description="Inference and downstream classifier grid benchmark",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    schedule=[encoder_checkpoints],
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1},
    params={
        "config": Param(
            "configs/benchmark.yaml",
            type="string",
            description="Path to benchmark grid configuration file",
        ),
        "protocol": Param(
            "fixed_and_tuned",
            type="string",
            enum=["frozen", "fixed_and_tuned", "full"],
            description="Classifier evaluation protocol",
        ),
    },
    tags=["arxiv", "benchmark", "mrl", "embeddings"],
) as dag:
    t_plan = BashOperator(
        task_id="plan_grid",
        bash_command='uv run --locked arxiv-mrl bench plan --config "{{ params.config }}"',
        cwd=str(ROOT),
        doc_md="Resolves the benchmark grid (embedders, dimensions, classifiers, and seeds).",
    )

    with TaskGroup(
        "generate_embeddings",
        tooltip="Extract and cache embeddings",
        prefix_group_id=False,
    ) as embed_group:
        t_embed_baselines = BashOperator(
            task_id="embed_baselines",
            bash_command=(
                "uv run --locked arxiv-mrl bench embed --family baselines "
                '--config "{{ params.config }}"'
            ),
            cwd=str(ROOT),
            doc_md="Compute TF-IDF, SVD, and Word2Vec baseline embeddings.",
        )
        t_embed_encoders = BashOperator(
            task_id="embed_encoders",
            bash_command=(
                "uv run --locked arxiv-mrl bench embed --family encoders "
                '--config "{{ params.config }}"'
            ),
            cwd=str(ROOT),
            doc_md="Extract embeddings from trained neural encoders across nested dimensions.",
        )

    t_eval = BashOperator(
        task_id="evaluate_grid",
        bash_command=(
            'uv run --locked arxiv-mrl bench run-cells --config "{{ params.config }}" '
            '--protocol "{{ params.protocol }}"'
        ),
        cwd=str(ROOT),
        doc_md="Fits downstream classifiers and evaluates on validation/test splits.",
    )

    t_aggregate = BashOperator(
        task_id="aggregate_results",
        bash_command='uv run --locked arxiv-mrl bench aggregate --config "{{ params.config }}"',
        cwd=str(ROOT),
        doc_md="Aggregates cell metrics into results.parquet and MLflow tracking.",
    )

    t_significance = BashOperator(
        task_id="statistical_significance",
        bash_command='uv run --locked arxiv-mrl bench significance --config "{{ params.config }}"',
        cwd=str(ROOT),
        doc_md="Executes Friedman test and Nemenyi post-hoc pairwise critical difference.",
    )

    t_report = BashOperator(
        task_id="generate_report",
        bash_command='uv run --locked arxiv-mrl bench report --config "{{ params.config }}"',
        cwd=str(ROOT),
        doc_md="Generates comparison markdown tables and visualization charts.",
    )

    t_plan >> embed_group >> t_eval >> t_aggregate >> t_significance >> t_report
