"""Embedding benchmark DAG: executes representation & classifier grid evaluation.

DAG id: arxiv_embedding_benchmark
Scheduling: data-aware schedule on Asset("arxiv://encoder_checkpoints")
            or manually triggered for baseline evaluation.
Stages:
  1. plan_grid: resolves the embedder x dimension x classifier matrix
  2. generate_embeddings: generates vector representations
  3. evaluate_grid: tunes and fits every classifier on every embedder x width (resumable)
  4. compute_custom_metrics: taxonomy-weighted / cross-list accuracy, retention, HACE, alignment
  5. aggregate_results: builds comparison matrix and long-format results.parquet
  6. statistical_significance: performs Friedman & Nemenyi critical-difference tests
  7. generate_report: renders markdown summary and visualization plots
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Asset, Param, TaskGroup

ROOT = Path(__file__).resolve().parents[1]

RUN_ID_ARG = (
    ' --run-id "{{ (dag_run.conf or {}).get(\'run_id\') or params.run_id or ts_nodash }}"'
)

encoder_checkpoints = Asset("arxiv://encoder_checkpoints")

# macOS / Apple-Accelerate safety: prevent BLAS fork-safety crashes in
# subprocesses spawned by sklearn's joblib/loky backend.
_SAFE_ENV = {
    "OBJC_DISABLE_INITIALIZE_FORK_SAFETY": "YES",    # prevent Accelerate ObjC fork crash
    "OMP_NUM_THREADS": "1",                          # OpenMP: 1 thread per worker
    "MKL_NUM_THREADS": "1",                          # Intel MKL
    "OPENBLAS_NUM_THREADS": "1",                     # OpenBLAS
    "VIRTUAL_ENV": "",                               # clear Airflow's venv so uv picks .venv
}

with DAG(
    dag_id="arxiv_embedding_benchmark",
    description="Inference and downstream classifier grid benchmark",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    schedule=[encoder_checkpoints],
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1},
    params={
        "run_id": Param(
            "",
            type="string",
            description="Results folder outputs/<run_id>/ (blank = this run's timestamp).",
        ),
        "config": Param(
            "configs/benchmark.yaml",
            type="string",
            description="Path to benchmark grid configuration file",
        ),
        "tuning": Param(
            "config",
            type="string",
            enum=["config", "none", "grid", "random"],
            description="Hyper-parameter search; 'config' keeps tuning.method from the grid YAML",
        ),
    },
    tags=["arxiv", "benchmark", "mrl", "embeddings"],
) as dag:
    t_plan = BashOperator(
        task_id="plan_grid",
        bash_command='uv run --locked arxiv-mrl bench plan --config "{{ params.config }}"' + RUN_ID_ARG,
        env=_SAFE_ENV,
        append_env=True,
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
                '--config "{{ params.config }}"' + RUN_ID_ARG
            ),
            env=_SAFE_ENV,
            append_env=True,
            cwd=str(ROOT),
            doc_md="Compute TF-IDF, SVD, and Word2Vec baseline embeddings.",
        )
        t_embed_encoders = BashOperator(
            task_id="embed_encoders",
            bash_command=(
                "uv run --locked python scripts/bench_embed.py --family encoders "
                '--config "{{ params.config }}"' + RUN_ID_ARG
            ),
            env=_SAFE_ENV,
            append_env=True,
            cwd=str(ROOT),
            doc_md="Extract embeddings from trained neural encoders across nested dimensions.",
        )

    t_eval = BashOperator(
        task_id="evaluate_grid",
        bash_command=(
            'uv run --locked arxiv-mrl bench run-cells --config "{{ params.config }}" '
            "{% if params.tuning != 'config' %}--tuning {{ params.tuning }}{% endif %}"
            + RUN_ID_ARG
        ),
        env=_SAFE_ENV,
        append_env=True,
        cwd=str(ROOT),
        doc_md="Fits downstream classifiers and evaluates on validation/test splits.",
    )

    t_metrics = BashOperator(
        task_id="compute_custom_metrics",
        bash_command='uv run --locked arxiv-mrl bench metrics --config "{{ params.config }}"' + RUN_ID_ARG,
        env=_SAFE_ENV,
        append_env=True,
        cwd=str(ROOT),
        doc_md=(
            "Computes the research-question metrics (TWA, CLA, retention/AURC, HACE, TAS, CDI) "
            "from the saved predictions and cached embeddings."
        ),
    )

    t_aggregate = BashOperator(
        task_id="aggregate_results",
        bash_command='uv run --locked arxiv-mrl bench aggregate --config "{{ params.config }}"' + RUN_ID_ARG,
        env=_SAFE_ENV,
        append_env=True,
        cwd=str(ROOT),
        doc_md="Aggregates cell metrics into results.parquet and MLflow tracking.",
    )

    t_significance = BashOperator(
        task_id="statistical_significance",
        bash_command='uv run --locked arxiv-mrl bench significance --config "{{ params.config }}"' + RUN_ID_ARG,
        env=_SAFE_ENV,
        append_env=True,
        cwd=str(ROOT),
        doc_md="Executes Friedman test and Nemenyi post-hoc pairwise critical difference.",
    )

    t_report = BashOperator(
        task_id="generate_report",
        bash_command='uv run --locked arxiv-mrl bench report --config "{{ params.config }}"' + RUN_ID_ARG,
        env=_SAFE_ENV,
        append_env=True,
        cwd=str(ROOT),
        doc_md="Generates comparison markdown tables and visualization charts.",
    )

    t_plan >> embed_group >> t_eval >> t_metrics >> t_aggregate >> t_significance >> t_report
