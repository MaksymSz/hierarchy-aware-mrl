# 00 — Initial Project Setup & Environment Configuration

This document outlines the initial setup, infrastructure decisions, environment separation, bug fixes, and project tracking configuration established for the **Hierarchical arXiv Matryoshka Representation Learning (MRL)** repository.

---

## 1. Architecture & Dual-Environment Strategy

To ensure reproducibility and prevent dependency conflicts between heavy machine learning libraries (PyTorch, Hugging Face, Torchmetrics) and orchestration tooling, the project implements a **strict dual-virtualenv architecture**:

```
hierarchy-aware-mrl/
├── .venv/               # ML & Development Environment (Managed by uv)
│   ├── Python 3.12
│   └── PyTorch, Lightning, Hydra, MLflow, Torchmetrics, Ruff, Mypy, Pytest
│
└── .airflow-venv/       # Workflow Orchestration Environment
    ├── Python 3.12
    └── Apache Airflow 3.1.8 (pinned via official constraints file)
```

### Why Separate Environments?
- Apache Airflow carries an extensive, opinionated dependency tree (Celery, Flask, Pydantic, SQLAlchemy) that frequently clashes with ML and deep learning libraries.
- Decoupling environments allows the orchestration layer to trigger pipeline commands via isolated CLI subprocesses (`arxiv-mrl ...`) without polluting the runtime ML environment.

---

## 2. Environment Setup & Dependency Management

### ML & Development Environment (`.venv`)
Managed with [`uv`](https://github.com/astral-sh/uv) for fast, deterministic installs:

```bash
# Sync locked dependencies including development tools
make setup
# equivalent to: uv sync --locked --group dev
```

Key dependencies:
- **Core / ML:** `torch`, `lightning`, `torchmetrics`, `hydra-core`, `mlflow`, `tensorboard`, `pandas`, `tqdm`, `nltk`
- **Tooling / QA:** `ruff`, `mypy`, `pytest`

### Orchestration Environment (`.airflow-venv`)
Installed using official constraints for Apache Airflow 3.1.8 on Python 3.12:

```bash
make workflow-install
```

Internal steps executed by `Makefile`:
1. `uv venv --python 3.12 .airflow-venv`
2. `uv pip install --python .airflow-venv/bin/python --group workflow --constraint https://raw.githubusercontent.com/apache/airflow/constraints-3.1.8/constraints-3.12.txt`
3. Installs `pytest` into the workflow environment for DAG validation.

---

## 3. Airflow Setup & Path Resolution Fixes

### Airflow Configuration
Airflow is configured to store all state locally within the project directory:
- `AIRFLOW_HOME`: `$(CURDIR)/.airflow`
- `AIRFLOW__CORE__DAGS_FOLDER`: `$(CURDIR)/dags`
- `AIRFLOW__CORE__LOAD_EXAMPLES`: `False`

### Bug Fix: Executable Path Resolution
**Issue Encountered:**  
When executing `airflow standalone`, internal components (and child process spawning) failed with:
```
FileNotFoundError: [Errno 2] No such file or directory: 'airflow'
```
**Resolution:**  
Modified the `Makefile` recipes for `airflow` and `airflow-trigger` to explicitly prepend the virtual environment's `bin/` directory to `PATH`:
```makefile
airflow:
	PATH="$(CURDIR)/$(AIRFLOW_ENV)/bin:$$PATH" $(AIRFLOW_ENV)/bin/airflow standalone

airflow-trigger:
	PATH="$(CURDIR)/$(AIRFLOW_ENV)/bin:$$PATH" $(AIRFLOW_ENV)/bin/airflow dags trigger arxiv_data_pipeline --conf '{"experiment":"$(EXPERIMENT)","target_papers_per_domain":$(TARGET_PAPERS)}'
```

### Accessing Airflow Web UI
- **URL:** [http://localhost:8080](http://localhost:8080)
- **Admin Password:** Auto-generated upon first run and stored at `.airflow/standalone_admin_password.txt`
- **Default Username:** `admin`

---

## 4. Code Quality & Verification Targets

The project includes standard Makefile commands for quality control:

| Target | Command | Description |
|---|---|---|
| `make check` | `lint typecheck test` | Complete QA check |
| `make lint` | `ruff check . && ruff format --check .` | Fast linting and style checking |
| `make format` | `ruff check --fix . && ruff format .` | Auto-format codebase |
| `make typecheck`| `mypy` | Strict static type checking |
| `make test` | `pytest` | Runs unit and integration tests |
| `make smoke` | `arxiv-mrl validate` | Validates configuration for all 4 experiments |
| `make airflow-check` | `pytest tests/test_airflow.py -m airflow` | Validates Airflow DAG integrity |

---

## 5. Pipeline Stages & CLI Interface

The project implements a unified CLI (`arxiv-mrl`) exposing the core pipeline stages:
1. **`make collect`**: Fetch raw arXiv XML metadata via OAI-PMH API.
2. **`make preprocess`**: Clean text, deduplicate records, build label maps, compute chronological splits.
3. **`make train`**: Train the neural model (BiGRU attention encoder + MRL heads).
4. **`make evaluate`**: Compute hierarchical classification and retrieval metrics.
5. **`make pipeline`**: Sequential end-to-end execution of all stages.

All stages accept an experiment selector (`EXPERIMENT=baseline|mrl|hierarchical|hierarchy_mrl`).