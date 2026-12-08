"""End-to-end orchestration: data pipeline -> encoder training -> embedding benchmark.

DAG id: arxiv_full_pipeline
Scheduling: manual.

Each stage is its own DAG and still runs on its own (the data pipeline emits
``arxiv://processed_dataset``, training emits ``arxiv://encoder_checkpoints``, and the benchmark
runs on that asset). This DAG triggers the three stages in order and waits for each to finish, so
one run gives a single status page for the whole experiment.

"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import yaml
from airflow.providers.standard.operators.python import ShortCircuitOperator
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import DAG, Param

STAGES = ("data", "training", "benchmark")
POKE_SECONDS = 120
EXPERIMENTS = ("baseline", "mrl", "hierarchical", "hierarchy_mrl")
ROOT = Path(__file__).resolve().parents[1]
_FALLBACK_DOMAINS = ["cs", "math", "physics", "stat", "eess", "q-bio", "q-fin", "econ"]


def _default_domains() -> list[str]:
    """Domain keys from ``configs/data.yaml``, the same default the data pipeline offers."""
    try:
        with (ROOT / "configs" / "data.yaml").open(encoding="utf-8") as fh:
            return list(yaml.safe_load(fh).get("domains", [])) or _FALLBACK_DOMAINS
    except Exception:  # noqa: BLE001
        return _FALLBACK_DOMAINS


DEFAULT_DOMAINS = _default_domains()


def _available_experiments() -> list[str]:
    """Experiment names with a ``configs/experiments/<name>.yaml`` file."""
    found = sorted(p.stem for p in (ROOT / "configs" / "experiments").glob("*.yaml"))
    return found or list(EXPERIMENTS)


def _stage_enabled(stage: str, params: dict[str, object]) -> bool:
    """True when ``stage`` is listed in ``params.stages``."""
    selected = params.get("stages") or STAGES
    return isinstance(selected, (list, tuple)) and stage in selected


def _gate(stage: str) -> ShortCircuitOperator:
    return ShortCircuitOperator(
        task_id=f"gate_{stage}",
        python_callable=_stage_enabled,
        op_kwargs={"stage": stage},
        ignore_downstream_trigger_rules=False,
        trigger_rule="none_failed",
        doc_md=f"Runs the `{stage}` stage only when it is listed in `params.stages`.",
    )


def _trigger(task_id: str, dag_id: str, conf: dict[str, object]) -> TriggerDagRunOperator:
    return TriggerDagRunOperator(
        task_id=task_id,
        trigger_dag_id=dag_id,
        conf=conf,
        wait_for_completion=True,
        poke_interval=POKE_SECONDS,
        trigger_rule="none_failed",
        doc_md=f"Triggers `{dag_id}` and waits until its run succeeds (fails if it fails).",
    )


with DAG(
    dag_id="arxiv_full_pipeline",
    description="Run data pipeline, encoder training and the embedding benchmark in order",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    render_template_as_native_obj=True,
    params={
        "run_id": Param(
            "",
            type="string",
            description="Results folder outputs/<run_id>/ (blank = this run's timestamp).",
        ),
        "stages": Param(
            list(STAGES),
            type="array",
            items={"type": "string", "enum": list(STAGES)},
            description="Stages to run, in the fixed order data -> training -> benchmark.",
        ),
        "experiments": Param(
            list(EXPERIMENTS),
            type="array",
            items={"type": "string", "enum": _available_experiments()},
            description="Experiments to train (configs/experiments/<name>.yaml).",
        ),
        "target_papers_per_domain": Param(
            0, type="integer", description="Papers per domain (0 = config default)."
        ),
        "domains": Param(
            DEFAULT_DOMAINS,
            type=["array", "null"],
            description=(
                "List of arXiv domain keys to harvest in parallel. "
                f"Available: {', '.join(DEFAULT_DOMAINS[:4])}, …. "
                "Pass null or [] to use the default domain list from configs/data.yaml."
            ),
        ),
        "benchmark_config": Param(
            "configs/benchmark.yaml", type="string", description="Benchmark grid configuration."
        ),
        "tuning": Param(
            "config",
            type="string",
            enum=["config", "none", "grid", "random"],
            description="Hyper-parameter search for the benchmark ('config' = use the YAML).",
        ),
    },
    tags=["arxiv", "orchestration", "mrl"],
) as dag:
    gate_data = _gate("data")
    run_data = _trigger(
        "run_data_pipeline",
        "arxiv_data_pipeline",
        {
            "target_papers_per_domain": "{{ params.target_papers_per_domain }}",
            "domains": "{{ params.domains }}",
            "run_id": "{{ params.run_id or ts_nodash }}",
            "emit_asset": False,
        },
    )

    gate_training = _gate("training")
    run_training = _trigger(
        "run_encoder_training",
        "arxiv_encoder_training",
        {"experiments": "{{ params.experiments }}", "emit_asset": False},
    )

    gate_benchmark = _gate("benchmark")
    run_benchmark = _trigger(
        "run_embedding_benchmark",
        "arxiv_embedding_benchmark",
        {
            "config": "{{ params.benchmark_config }}",
            "tuning": "{{ params.tuning }}",
            "run_id": "{{ params.run_id or ts_nodash }}",
        },
    )

    (gate_data >> run_data >> gate_training >> run_training >> gate_benchmark >> run_benchmark)
