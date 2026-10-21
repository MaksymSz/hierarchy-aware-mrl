"""Manual research DAG with per-domain harvest fan-out and post-merge step."""

from datetime import UTC, datetime
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param, TaskGroup

ROOT = Path(__file__).resolve().parents[1]


_DOMAIN_EXAMPLES = "cs, math, physics, ..."

with DAG(
    dag_id="arxiv_mrl_research",
    description=("Per-domain harvest (fan-out) → merge → preprocess → train → evaluate"),
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 0},
    params={
        "experiment": Param(
            "baseline",
            type="string",
            pattern="^[A-Za-z0-9][A-Za-z0-9_-]*$",
            description="Experiment config name (configs/experiments/<name>.yaml)",
        ),
        "target_papers_per_domain": Param(
            0,
            type="integer",
            description=(
                "Papers to fetch per domain (0 = use config default). "
                "Total corpus size will be ≤ N_domains × this value after dedup."
            ),
        ),
        "domains": Param(
            ["cs", "math"],
            type=["array", "null"],
            description=(
                f"List of arXiv domain keys to harvest in parallel. "
                f"Available: {_DOMAIN_EXAMPLES}. "
                "Pass null or [] to harvest all arXiv (no set filter, single job)."
            ),
        ),
    },
    tags=["arxiv", "research", "mrl"],
) as dag:
    DEFAULT_DOMAINS = ["cs", "math", "physics", "stat", "eess", "q-bio", "q-fin", "econ"]

    with TaskGroup(
        "ingest",
        tooltip="Parallel ingestion across arXiv domains",
        prefix_group_id=False,
    ) as ingest_group:
        ingest_tasks = [
            BashOperator(
                task_id=f"ingest_{domain.replace('.', '_').replace('-', '_')}",
                bash_command=(
                    "make collect"
                    ' EXPERIMENT="$MRL_EXPERIMENT"'
                    ' TARGET_PAPERS="$MRL_TARGET_PAPERS"'
                    ' DOMAIN="$MRL_DOMAIN"'
                ),
                cwd=str(ROOT),
                env={
                    "MRL_EXPERIMENT": "{{ params.experiment }}",
                    "MRL_TARGET_PAPERS": "{{ params.target_papers_per_domain }}",
                    "MRL_DOMAIN": domain,
                },
                append_env=True,
                skip_on_exit_code=None,
            )
            for domain in DEFAULT_DOMAINS
        ]

    merge = BashOperator(
        task_id="merge_manifests",
        bash_command=('make merge EXPERIMENT="$MRL_EXPERIMENT" DOMAINS="$MRL_DOMAINS"'),
        cwd=str(ROOT),
        env={
            "MRL_EXPERIMENT": "{{ params.experiment }}",
            "MRL_DOMAINS": (
                "{% set dom = params.domains %}"
                "{% if dom %}{{ dom | join(' ') }}{% else %}"
                + " ".join(DEFAULT_DOMAINS)
                + "{% endif %}"
            ),
        },
        append_env=True,
        skip_on_exit_code=None,
    )

    ingest_group >> merge

    with TaskGroup(
        "preprocessing",
        tooltip="Deduplication, chronological split, vocabulary, and label maps",
        prefix_group_id=False,
    ) as preprocess_group:
        _prep_env = {"MRL_EXPERIMENT": "{{ params.experiment }}"}
        _prep_common = {
            "cwd": str(ROOT),
            "env": _prep_env,
            "append_env": True,
            "skip_on_exit_code": None,
        }

        t_dedup = BashOperator(
            task_id="deduplicate",
            bash_command='make preprocess STEP=dedup EXPERIMENT="$MRL_EXPERIMENT"',
            **_prep_common,
        )
        t_split = BashOperator(
            task_id="chronological_split",
            bash_command='make preprocess STEP=split EXPERIMENT="$MRL_EXPERIMENT"',
            **_prep_common,
        )
        t_vocab = BashOperator(
            task_id="fit_vocabulary",
            bash_command='make preprocess STEP=vocab EXPERIMENT="$MRL_EXPERIMENT"',
            **_prep_common,
        )
        t_labels = BashOperator(
            task_id="fit_label_maps",
            bash_command='make preprocess STEP=labels EXPERIMENT="$MRL_EXPERIMENT"',
            **_prep_common,
        )
        t_tensors = BashOperator(
            task_id="cache_tensors",
            bash_command='make preprocess STEP=tensors EXPERIMENT="$MRL_EXPERIMENT"',
            **_prep_common,
        )
        t_dedup >> t_split >> [t_vocab, t_labels] >> t_tensors

    downstream_stages = [
        BashOperator(
            task_id=stage,
            bash_command=f'make {stage} EXPERIMENT="$MRL_EXPERIMENT"',
            cwd=str(ROOT),
            env={"MRL_EXPERIMENT": "{{ params.experiment }}"},
            append_env=True,
            skip_on_exit_code=None,
        )
        for stage in ("train", "evaluate")
    ]

    merge >> preprocess_group >> downstream_stages[0]
    for upstream, downstream in zip(downstream_stages, downstream_stages[1:], strict=False):
        upstream >> downstream
