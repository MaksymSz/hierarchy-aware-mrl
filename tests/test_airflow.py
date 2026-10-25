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
def test_data_pipeline_dag_structure() -> None:
    """The new arxiv_data_pipeline DAG has the correct id, params, and task structure."""
    pytest.importorskip("airflow")
    path = Path(__file__).resolve().parents[1] / "dags" / "arxiv_data_pipeline.py"
    assert path.exists(), f"New DAG file not found: {path}"
    spec = importlib.util.spec_from_file_location("data_pipeline_dag", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dag = module.dag

    assert dag.dag_id == "arxiv_data_pipeline", (
        f"Expected dag_id='arxiv_data_pipeline', got '{dag.dag_id}'"
    )
    assert dag.schedule is None
    assert dag.catchup is False
    assert dag.max_active_runs == 1

    params = dag.params
    assert "experiment" in params
    assert "target_papers_per_domain" in params, "Param 'target_papers_per_domain' missing (P2 fix)"
    assert "domains" in params
    assert "target_papers" not in params, "Old param 'target_papers' should be gone (P2 fix)"


@pytest.mark.airflow
def test_data_pipeline_dag_uses_params_domains_for_ingest() -> None:
    """Ingest tasks must be dynamically mapped over params.domains (P1 fix)."""
    pytest.importorskip("airflow")
    path = Path(__file__).resolve().parents[1] / "dags" / "arxiv_data_pipeline.py"
    spec = importlib.util.spec_from_file_location("data_pipeline_dag", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dag = module.dag

    task_ids = set(dag.task_ids)
    assert "merge_manifests" in task_ids
    assert "deduplicate" in task_ids
    assert "chronological_split" in task_ids
    assert "fit_vocabulary" in task_ids
    assert "fit_label_maps" in task_ids
    assert "cache_tensors" in task_ids
    assert "emit_dataset_asset" in task_ids

    for domain in _DEFAULT_DOMAINS:
        old_id = _domain_to_group_prefix(domain)
        assert old_id not in task_ids, (
            f"Hard-coded ingest task '{old_id}' found — ingest must be dynamically mapped (P1 fix)"
        )


@pytest.mark.airflow
def test_data_pipeline_dag_preprocessing_task_dependencies() -> None:
    """Preprocessing tasks must have the correct dependency chain."""
    pytest.importorskip("airflow")
    path = Path(__file__).resolve().parents[1] / "dags" / "arxiv_data_pipeline.py"
    spec = importlib.util.spec_from_file_location("data_pipeline_dag", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dag = module.dag

    assert dag.get_task("merge_manifests").downstream_task_ids == {"validate_raw"}
    assert dag.get_task("validate_raw").downstream_task_ids == {"clean_records"}
    assert dag.get_task("clean_records").downstream_task_ids == {"deduplicate"}
    assert dag.get_task("deduplicate").downstream_task_ids == {"chronological_split"}
    assert dag.get_task("chronological_split").downstream_task_ids == {
        "fit_vocabulary",
        "fit_label_maps",
        "compute_class_weights",
        "build_views",
    }
    assert dag.get_task("fit_vocabulary").downstream_task_ids == {"cache_tensors"}
    assert dag.get_task("fit_label_maps").downstream_task_ids == {"cache_tensors"}
    assert dag.get_task("compute_class_weights").downstream_task_ids == {"cache_tensors"}
    assert dag.get_task("build_views").downstream_task_ids == {"cache_tensors"}
    assert dag.get_task("cache_tensors").downstream_task_ids == {"validate_processed"}
    assert dag.get_task("validate_processed").downstream_task_ids == {"generate_eda_report"}
    assert dag.get_task("generate_eda_report").downstream_task_ids == {"emit_dataset_asset"}


@pytest.mark.airflow
def test_encoder_training_dag_structure() -> None:
    """The arxiv_encoder_training DAG has the correct structure and asset dependency."""
    pytest.importorskip("airflow")
    path = Path(__file__).resolve().parents[1] / "dags" / "arxiv_encoder_training.py"
    assert path.exists(), f"DAG file not found: {path}"
    spec = importlib.util.spec_from_file_location("encoder_training_dag", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dag = module.dag

    assert dag.dag_id == "arxiv_encoder_training"
    assert dag.catchup is False
    assert dag.max_active_runs == 1

    task_ids = set(dag.task_ids)
    for exp in ("baseline", "mrl", "hierarchical", "hierarchy_mrl"):
        task_id = f"train_{exp}"
        assert task_id in task_ids
        assert dag.get_task(task_id).downstream_task_ids == {"emit_checkpoints_asset"}
    assert "emit_checkpoints_asset" in task_ids


@pytest.mark.airflow
def test_embedding_benchmark_dag_structure() -> None:
    """The arxiv_embedding_benchmark DAG has the expected tasks and dependency chain."""
    pytest.importorskip("airflow")
    path = Path(__file__).resolve().parents[1] / "dags" / "arxiv_embedding_benchmark.py"
    assert path.exists(), f"DAG file not found: {path}"
    spec = importlib.util.spec_from_file_location("benchmark_dag", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dag = module.dag

    assert dag.dag_id == "arxiv_embedding_benchmark"
    assert dag.catchup is False
    assert dag.max_active_runs == 1

    task_ids = set(dag.task_ids)
    expected = {
        "plan_grid",
        "embed_baselines",
        "embed_encoders",
        "evaluate_grid",
        "aggregate_results",
        "statistical_significance",
        "generate_report",
    }
    assert expected.issubset(task_ids)
    assert dag.get_task("plan_grid").downstream_task_ids == {"embed_baselines", "embed_encoders"}
    assert dag.get_task("statistical_significance").downstream_task_ids == {"generate_report"}
