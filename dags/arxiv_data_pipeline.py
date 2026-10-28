"""Data ingestion DAG: per-domain harvest fan-out → merge → preprocess.

DAG id: arxiv_data_pipeline
Scheduling: manual or @weekly.
Domain list is driven by ``params.domains``; ingest tasks are dynamically
mapped so the number of parallel ingest runs equals ``len(params.domains)``.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import yaml
from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.python import ShortCircuitOperator
from airflow.sdk import DAG, Asset, Param, task

ROOT = Path(__file__).resolve().parents[1]

_DATA_YAML = ROOT / "configs" / "data.yaml"
try:
    with _DATA_YAML.open(encoding="utf-8") as _fh:
        _data_yaml = yaml.safe_load(_fh)
    DEFAULT_DOMAINS: list[str] = list(_data_yaml.get("domains", []))
except Exception:  # noqa: BLE001
    DEFAULT_DOMAINS = ["cs", "math", "physics", "stat", "eess", "q-bio", "q-fin", "econ"]

if not DEFAULT_DOMAINS:
    DEFAULT_DOMAINS = ["cs", "math", "physics", "stat", "eess", "q-bio", "q-fin", "econ"]

processed_dataset = Asset("arxiv://processed_dataset")


def _emit_enabled(params: dict[str, object], dag_run: object = None) -> bool:
    """Gate for the asset-emitting task: false when an orchestrator drives the next stage.

    The run conf wins over the param default, so this works whether or not Airflow merges
    ``dag_run.conf`` into ``params``.
    """
    conf = getattr(dag_run, "conf", None) or {}
    return bool(conf.get("emit_asset", params.get("emit_asset", True)))


_DOMAIN_EXAMPLES = ", ".join(DEFAULT_DOMAINS[:4]) + ", …"

with DAG(
    dag_id="arxiv_data_pipeline",
    description="Per-domain harvest (fan-out) → merge → preprocess → validate → EDA",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 2},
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
            DEFAULT_DOMAINS,
            type=["array", "null"],
            description=(
                f"List of arXiv domain keys to harvest in parallel. "
                f"Available: {_DOMAIN_EXAMPLES}. "
                "Pass null or [] to use the default domain list from configs/data.yaml."
            ),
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
    tags=["arxiv", "data", "mrl"],
) as dag:
    # @task helper: resolves the domain list from params (null / [] → default)
    @task
    def resolve_domains(domains: object = None, **context: object) -> list[str]:  # type: ignore[misc]
        """Return the effective domain list, falling back to the config default."""
        import ast

        val = domains
        if val is None and "params" in context:
            p = context["params"]
            val = getattr(p, "domains", None) or (p.get("domains") if isinstance(p, dict) else None)

        if isinstance(val, str):
            try:
                parsed = ast.literal_eval(val)
                if isinstance(parsed, (list, tuple)):
                    filtered = [str(d).strip() for d in parsed if d]
                    if filtered:
                        return filtered
            except (ValueError, SyntaxError):
                pass
            cleaned = [d.strip(" '\"[]\r\n") for d in val.replace("\n", ",").split(",")]
            filtered = [d for d in cleaned if d]
            if filtered:
                return filtered

        if isinstance(val, (list, tuple)):
            filtered = [str(d).strip() for d in val if d]
            if filtered:
                return filtered

        return list(DEFAULT_DOMAINS)

    effective_domains = resolve_domains("{{ params.domains }}")  # type: ignore[arg-type]

    # Ingest: one BashOperator per domain, dynamically mapped
    ingest = BashOperator.partial(
        task_id="ingest",
        bash_command=(
            "uv run --locked arxiv-mrl collect"
            ' --experiment "{{ params.experiment }}"'
            ' --domain "$MRL_DOMAIN"'
            "{% if params.target_papers_per_domain and params.target_papers_per_domain != 0 %}"
            " --target-papers {{ params.target_papers_per_domain }}"
            "{% endif %}"
        ),
        cwd=str(ROOT),
        append_env=True,
        skip_on_exit_code=None,
    ).expand(
        env=effective_domains.map(  # type: ignore[attr-defined]
            lambda d: {"MRL_DOMAIN": d}
        )
    )

    # Merge: single task that receives all domain manifests
    merge = BashOperator(
        task_id="merge_manifests",
        bash_command=(
            "DOMAIN_LIST=\"{{ task_instance.xcom_pull(task_ids='resolve_domains')"
            " | join(' ') }}\"; "
            'uv run --locked arxiv-mrl merge --experiment "$MRL_EXPERIMENT" --domains $DOMAIN_LIST'
        ),
        cwd=str(ROOT),
        env={"MRL_EXPERIMENT": "{{ params.experiment }}"},
        append_env=True,
        skip_on_exit_code=None,
        doc_md=(
            "Merge per-domain manifest files into a single `data/raw/manifest.jsonl`. "
            "Deduplicates by canonical arXiv ID."
        ),
    )

    validate_raw = BashOperator(
        task_id="validate_raw",
        bash_command=(
            'uv run --locked arxiv-mrl validate-data --stage raw --experiment "$MRL_EXPERIMENT"'
        ),
        cwd=str(ROOT),
        env={"MRL_EXPERIMENT": "{{ params.experiment }}"},
        append_env=True,
        skip_on_exit_code=None,
        doc_md="Validate raw merged manifest: types, non-null, date format, category non-empty.",
    )

    # Preprocessing TaskGroup
    from airflow.sdk import TaskGroup

    with TaskGroup(
        "preprocessing",
        tooltip="Cleaning, deduplication, chronological split, views, vocab, labels, weights",
        prefix_group_id=False,
    ) as preprocess_group:
        _prep_env = {"MRL_EXPERIMENT": "{{ params.experiment }}"}
        _prep_common: dict[str, object] = {
            "cwd": str(ROOT),
            "env": _prep_env,
            "append_env": True,
            "skip_on_exit_code": None,
        }

        t_clean = BashOperator(
            task_id="clean_records",
            bash_command=(
                'uv run --locked arxiv-mrl preprocess --experiment "$MRL_EXPERIMENT" --step clean'
            ),
            doc_md="Clean LaTeX, HTML entities, placeholders, filter withdrawn and non-English.",
            **_prep_common,
        )
        t_dedup = BashOperator(
            task_id="deduplicate",
            bash_command=(
                'uv run --locked arxiv-mrl preprocess --experiment "$MRL_EXPERIMENT" --step dedup'
            ),
            doc_md="Two-pass deduplication: canonical ID then text hash.",
            **_prep_common,
        )
        t_split = BashOperator(
            task_id="chronological_split",
            bash_command=(
                'uv run --locked arxiv-mrl preprocess --experiment "$MRL_EXPERIMENT" --step split'
            ),
            doc_md="Chronological 80/10/10 split with date-tie handling.",
            **_prep_common,
        )
        t_vocab = BashOperator(
            task_id="fit_vocabulary",
            bash_command=(
                'uv run --locked arxiv-mrl preprocess --experiment "$MRL_EXPERIMENT" --step vocab'
            ),
            doc_md="Fit vocabulary on train split only.",
            **_prep_common,
        )
        t_labels = BashOperator(
            task_id="fit_label_maps",
            bash_command=(
                'uv run --locked arxiv-mrl preprocess --experiment "$MRL_EXPERIMENT" --step labels'
            ),
            doc_md="Fit group/archive/category label maps on train split only.",
            **_prep_common,
        )
        t_weights = BashOperator(
            task_id="compute_class_weights",
            bash_command=(
                'uv run --locked arxiv-mrl preprocess --experiment "$MRL_EXPERIMENT" --step weights'
            ),
            doc_md="Compute effective-number class weights (Cui et al. 2019) on train counts.",
            **_prep_common,
        )
        t_views = BashOperator(
            task_id="build_views",
            bash_command=(
                'uv run --locked arxiv-mrl preprocess --experiment "$MRL_EXPERIMENT" --step views'
            ),
            doc_md="Build multi-view token representations (raw, neural, sparse, etc.) as parquet.",
            **_prep_common,
        )
        t_tensors = BashOperator(
            task_id="cache_tensors",
            bash_command=(
                'uv run --locked arxiv-mrl preprocess --experiment "$MRL_EXPERIMENT" --step tensors'
            ),
            doc_md="Build per-example tensor cache from the processed manifest.",
            **_prep_common,
        )
        t_clean >> t_dedup >> t_split >> [t_vocab, t_labels, t_weights, t_views] >> t_tensors

    validate_processed = BashOperator(
        task_id="validate_processed",
        bash_command=(
            "uv run --locked arxiv-mrl validate-data --stage processed "
            '--experiment "$MRL_EXPERIMENT"'
        ),
        cwd=str(ROOT),
        env={"MRL_EXPERIMENT": "{{ params.experiment }}"},
        append_env=True,
        skip_on_exit_code=None,
        doc_md="Quality gate: Pandera schema, split ratios +/-2%, no leakage, taxonomy checks.",
    )

    eda_report = BashOperator(
        task_id="generate_eda_report",
        bash_command='uv run --locked arxiv-mrl eda --experiment "$MRL_EXPERIMENT"',
        cwd=str(ROOT),
        env={"MRL_EXPERIMENT": "{{ params.experiment }}"},
        append_env=True,
        skip_on_exit_code=None,
        doc_md="Generate automated EDA report and 9 diagnostic figures under outputs/reports/.",
    )

    # Downstream: emit processed_dataset Asset for downstream DAGs
    gate_emit = ShortCircuitOperator(
        task_id="gate_emit_asset",
        python_callable=_emit_enabled,
        doc_md="Skips the asset emission when `params.emit_asset` is false (orchestrated run).",
    )

    emit = BashOperator(
        task_id="emit_dataset_asset",
        bash_command="echo 'processed_dataset ready'",
        cwd=str(ROOT),
        outlets=[processed_dataset],
        doc_md=(
            "Sentinel task that emits the `processed_dataset` Asset, triggering downstream DAGs."
        ),
    )

    (
        ingest
        >> merge
        >> validate_raw
        >> preprocess_group
        >> validate_processed
        >> eda_report
        >> gate_emit
        >> emit
    )
