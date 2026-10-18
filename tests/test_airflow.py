"""Runtime DAG checks, skipped outside the isolated workflow environment."""

import importlib.util
from pathlib import Path

import pytest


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
    assert set(dag.task_ids) == {
        "ingestion_and_cleaning.harvest_raw_pages",
        "ingestion_and_cleaning.clean_and_extract",
        "ingestion_and_cleaning.build_manifest",
        "preprocess",
        "train",
        "evaluate",
    }
    assert dag.get_task("ingestion_and_cleaning.harvest_raw_pages").downstream_task_ids == {
        "ingestion_and_cleaning.clean_and_extract"
    }
    assert dag.get_task("ingestion_and_cleaning.clean_and_extract").downstream_task_ids == {
        "ingestion_and_cleaning.build_manifest"
    }
    assert dag.get_task("ingestion_and_cleaning.build_manifest").downstream_task_ids == {
        "preprocess"
    }
    assert dag.get_task("preprocess").downstream_task_ids == {"train"}
    assert dag.get_task("train").downstream_task_ids == {"evaluate"}
    assert dag.get_task("evaluate").downstream_task_ids == set()
    for task in dag.tasks:
        assert task.skip_on_exit_code == []
