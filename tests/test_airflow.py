"""Runtime DAG checks, skipped outside the isolated workflow environment."""

import importlib.util
from pathlib import Path

import pytest

_DEFAULT_DOMAINS = ["cs", "math", "physics", "stat", "eess", "q-bio", "q-fin", "econ"]


def _domain_to_group_prefix(domain: str) -> str:
    """Convert a domain key to its TaskGroup id prefix."""
    slug = domain.replace(".", "_").replace("-", "_")
    return f"ingest_{slug}"


@pytest.mark.airflow
def test_manual_dag_stage_dependencies() -> None:
    pytest.importorskip("airflow")
    path = Path(__file__).resolve().parents[1] / "dags" / "arxiv_mrl_pipeline.py"
    spec = importlib.util.spec_from_file_location("research_dag", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dag = module.dag

    assert dag.schedule is None
    assert dag.catchup is False

    expected_task_ids = {_domain_to_group_prefix(domain) for domain in _DEFAULT_DOMAINS} | {
        "merge_manifests",
        "deduplicate",
        "chronological_split",
        "fit_vocabulary",
        "fit_label_maps",
        "cache_tensors",
        "train",
        "evaluate",
    }

    assert set(dag.task_ids) == expected_task_ids
    assert "ingest" in dag.task_group.children
    assert "preprocessing" in dag.task_group.children

    ingest_grp = dag.task_group.children["ingest"]
    for domain in _DEFAULT_DOMAINS:
        task_id = _domain_to_group_prefix(domain)
        assert task_id in ingest_grp.children
        assert dag.get_task(task_id).downstream_task_ids == {"merge_manifests"}

    prep_grp = dag.task_group.children["preprocessing"]
    for prep_task in (
        "deduplicate",
        "chronological_split",
        "fit_vocabulary",
        "fit_label_maps",
        "cache_tensors",
    ):
        assert prep_task in prep_grp.children

    assert dag.get_task("merge_manifests").downstream_task_ids == {"deduplicate"}
    assert dag.get_task("deduplicate").downstream_task_ids == {"chronological_split"}
    assert dag.get_task("chronological_split").downstream_task_ids == {
        "fit_vocabulary",
        "fit_label_maps",
    }
    assert dag.get_task("fit_vocabulary").downstream_task_ids == {"cache_tensors"}
    assert dag.get_task("fit_label_maps").downstream_task_ids == {"cache_tensors"}
    assert dag.get_task("cache_tensors").downstream_task_ids == {"train"}
    assert dag.get_task("train").downstream_task_ids == {"evaluate"}
    assert dag.get_task("evaluate").downstream_task_ids == set()

    for task in dag.tasks:
        assert task.skip_on_exit_code == []
