.DEFAULT_GOAL := help

UV ?= uv
EXPERIMENT ?= baseline
ARGS ?=
DOMAIN ?=
EMBEDDER ?=
PRETRAINED ?=
DOMAINS ?=
MLFLOW_HOST ?= 127.0.0.1
MLFLOW_PORT ?= 5000
MLFLOW_STORE ?= outputs/mlruns
AIRFLOW_PYTHON ?= 3.12
AIRFLOW_VERSION := 3.1.8
AIRFLOW_ENV := .airflow-venv
AIRFLOW_HOME := $(CURDIR)/.airflow
AIRFLOW__CORE__DAGS_FOLDER := $(CURDIR)/dags
AIRFLOW__CORE__LOAD_EXAMPLES := False
export AIRFLOW_HOME AIRFLOW__CORE__DAGS_FOLDER AIRFLOW__CORE__LOAD_EXAMPLES

.PHONY: bench-plan bench-embed bench-run bench-metrics bench-aggregate bench-significance bench-report bench adapter-5seed-prep adapter-5seed help setup lock test lint format typecheck check smoke validate collect collect-all merge preprocess pretrain train evaluate pipeline build clear stop workflow-install airflow airflow-init airflow-check airflow-trigger airflow-trigger-full mlflow

help:
	@echo "setup | lock | check | format | smoke | build"
	@echo "validate | collect | merge | preprocess | pretrain | train | evaluate | pipeline"
	@echo "workflow-install | airflow | airflow-check | airflow-trigger | airflow-trigger-full (Linux/WSL2)"
	@echo "Options: EXPERIMENT=baseline/mrl/hierarchical/hierarchy_mrl (+ _transformer variants) ARGS=--validate-only"
	@echo "bench-plan | bench-embed | bench-run | bench-metrics | bench-aggregate | bench-significance | bench-report | bench"
	@echo "         BENCH_CONFIG=configs/benchmark.yaml FAMILY=baselines|encoders SHARD=0/4 TUNING=none|grid|random"
	@echo "adapter-5seed-prep | adapter-5seed   5-seed adapter study -> outputs/adapter5_<run> (RUNS='protocols bases ablation efficiency')"
	@echo "clear   delete all generated data and outputs (asks first; FORCE=1 skips the prompt)"
	@echo "stop    stop running Airflow, MLflow, and project background processes"
	@echo "mlflow  (UI at http://$(MLFLOW_HOST):$(MLFLOW_PORT); override with MLFLOW_PORT=...)"
	@echo "         INIT_FROM=latest  (train: fine-tune from the newest pretrain run)"
	@echo "         DOMAIN=cs   (single domain for collect)"
	@echo "         DOMAINS='cs math physics'  (domains to merge)"
	@echo "         PRETRAINED=latest  (evaluate: a contrastively pre-trained backbone via linear probes)"
	@echo "         EMBEDDER=tfidf_svd  (evaluate: bow_svd tfidf_svd w2v minilm instead of a checkpoint)"

setup:
	$(UV) sync --locked --group dev --group bench --group tracking --group quality

lock:
	$(UV) lock

test:
	$(UV) run --locked pytest

lint:
	$(UV) run --locked ruff check .
	$(UV) run --locked ruff format --check .

format:
	$(UV) run --locked ruff check --fix .
	$(UV) run --locked ruff format .

typecheck:
	$(UV) run --locked mypy

check: lint typecheck test

smoke:
	$(UV) run --locked arxiv-mrl validate --experiment baseline
	$(UV) run --locked arxiv-mrl validate --experiment mrl
	$(UV) run --locked arxiv-mrl validate --experiment hierarchical
	$(UV) run --locked arxiv-mrl validate --experiment hierarchy_mrl
	$(UV) run --locked arxiv-mrl validate --experiment baseline_transformer
	$(UV) run --locked arxiv-mrl validate --experiment mrl_transformer
	$(UV) run --locked arxiv-mrl validate --experiment hierarchical_transformer
	$(UV) run --locked arxiv-mrl validate --experiment hierarchy_mrl_transformer

validate:
	$(UV) run --locked arxiv-mrl validate --experiment "$(EXPERIMENT)" $(ARGS)

TARGET_PAPERS ?=
STEP ?= all

collect:
	$(UV) run --locked arxiv-mrl collect --experiment "$(EXPERIMENT)" $(if $(filter-out 0,$(TARGET_PAPERS)),--target-papers $(TARGET_PAPERS)) $(if $(filter-out all,$(STEP)),--step $(STEP)) $(if $(DOMAIN),--domain $(DOMAIN)) $(ARGS)

# Harvest the same number of papers (TARGET_PAPERS) from each of HARVEST_DOMAINS, then merge.
HARVEST_DOMAINS ?= cs math physics

collect-all:
	@test -n "$(TARGET_PAPERS)" -a "$(TARGET_PAPERS)" != "0" || { echo "Usage: make collect-all TARGET_PAPERS=<n per domain>"; exit 1; }
	@for d in $(HARVEST_DOMAINS); do \
		$(MAKE) collect DOMAIN=$$d EXPERIMENT="$(EXPERIMENT)" TARGET_PAPERS="$(TARGET_PAPERS)" ARGS="$(ARGS)" || exit 1; \
	done
	$(MAKE) merge DOMAINS="$(HARVEST_DOMAINS)" EXPERIMENT="$(EXPERIMENT)" ARGS="$(ARGS)"

merge:
	$(UV) run --locked arxiv-mrl merge --experiment "$(EXPERIMENT)" $(if $(DOMAINS),--domains $(DOMAINS)) $(ARGS)

preprocess:
	$(UV) run --locked arxiv-mrl preprocess --experiment "$(EXPERIMENT)" $(if $(filter-out all,$(STEP)),--step $(STEP)) $(ARGS)

# Stage 1: self-supervised contrastive pre-training (no labels).
pretrain:
	$(UV) run --locked arxiv-mrl pretrain --experiment "$(EXPERIMENT)" $(ARGS)

# Supervised training. INIT_FROM=latest (or a checkpoint path) fine-tunes a pre-trained encoder.
INIT_FROM ?=

train:
	$(UV) run --locked arxiv-mrl train --experiment "$(EXPERIMENT)" $(if $(INIT_FROM),--init-from "$(INIT_FROM)") $(ARGS)

evaluate:
	$(UV) run --locked arxiv-mrl evaluate --experiment "$(EXPERIMENT)" $(if $(EMBEDDER),--embedder $(EMBEDDER)) $(if $(PRETRAINED),--pretrained "$(PRETRAINED)") $(ARGS)

# Embedder x width x classifier benchmark grid (see docs/05-benchmark.md).
BENCH_CONFIG ?=
FAMILY ?= all
SHARD ?=
TUNING ?=
BENCH_ARGS = $(if $(BENCH_CONFIG),--config $(BENCH_CONFIG)) $(ARGS)

bench-plan:
	$(UV) run --locked arxiv-mrl bench plan $(BENCH_ARGS)

bench-embed:
	$(UV) run --locked python scripts/bench_embed.py --family $(FAMILY) $(BENCH_ARGS)

bench-run:
	$(UV) run --locked arxiv-mrl bench run-cells $(if $(SHARD),--shard $(SHARD)) $(if $(TUNING),--tuning $(TUNING)) $(BENCH_ARGS)

bench-metrics:
	$(UV) run --locked arxiv-mrl bench metrics $(BENCH_ARGS)

bench-aggregate:
	$(UV) run --locked arxiv-mrl bench aggregate $(BENCH_ARGS)

bench-significance:
	$(UV) run --locked arxiv-mrl bench significance $(BENCH_ARGS)

bench-report:
	$(UV) run --locked arxiv-mrl bench report $(BENCH_ARGS)

# embed -> run-cells -> metrics -> aggregate -> significance -> report
bench:
	$(UV) run --locked arxiv-mrl bench all $(if $(SHARD),--shard $(SHARD)) $(if $(TUNING),--tuning $(TUNING)) $(BENCH_ARGS)

# Recursive invocations preserve order even under make -j.
pipeline:
	$(MAKE) collect EXPERIMENT="$(EXPERIMENT)" TARGET_PAPERS="$(TARGET_PAPERS)" ARGS="$(ARGS)"
	$(MAKE) preprocess EXPERIMENT="$(EXPERIMENT)" ARGS="$(ARGS)"
	$(MAKE) train EXPERIMENT="$(EXPERIMENT)" ARGS="$(ARGS)"
	$(MAKE) evaluate EXPERIMENT="$(EXPERIMENT)" ARGS="$(ARGS)"

build:
	$(UV) build

# Remove generated data/ and outputs/ (kept: taxonomy.json, .gitkeep, .venv, Airflow state).
clear:
	@./scripts/clear.sh $(if $(FORCE),--yes)

# Stop running Airflow, MLflow, and project background processes.
stop:
	@AIRFLOW_ENV="$(AIRFLOW_ENV)" AIRFLOW_HOME="$(AIRFLOW_HOME)" MLFLOW_PORT="$(MLFLOW_PORT)" ./scripts/stop.sh

# Orchestration dependencies are separate from the ML environment. POSIX only.
workflow-install:
	$(UV) venv --python $(AIRFLOW_PYTHON) $(AIRFLOW_ENV)
	$(UV) pip install --python $(AIRFLOW_ENV)/bin/python --group workflow --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-$(AIRFLOW_VERSION)/constraints-$(AIRFLOW_PYTHON).txt"
	$(UV) pip install --python $(AIRFLOW_ENV)/bin/python pytest

# Serve the MLflow UI over the file store that `make train` logs to (needs the `tracking` group).
mlflow:
	$(UV) run --locked --group tracking mlflow server --backend-store-uri "$(CURDIR)/$(MLFLOW_STORE)" --host $(MLFLOW_HOST) --port $(MLFLOW_PORT)

airflow:
	PATH="$(CURDIR)/$(AIRFLOW_ENV)/bin:$$PATH" $(AIRFLOW_ENV)/bin/airflow standalone

airflow-init:
	$(AIRFLOW_ENV)/bin/airflow db migrate
	$(AIRFLOW_ENV)/bin/airflow pools set gpu 1 'GPU slot for transformer encoding'
	$(AIRFLOW_ENV)/bin/airflow pools set cpu_heavy $(shell python3 -c 'import os; print(max(1, os.cpu_count()//2) if os.cpu_count() else 1)') 'CPU-heavy tasks (SVD, W2V)'

airflow-check:
	$(AIRFLOW_ENV)/bin/python -m pytest tests/test_airflow.py -m airflow

airflow-trigger:
	$(AIRFLOW_ENV)/bin/airflow dags trigger arxiv_data_pipeline --conf '{"target_papers_per_domain": $(if $(TARGET_PAPERS),$(TARGET_PAPERS),0), "domains": $(if $(DOMAINS),[$(shell echo '$(DOMAINS)' | sed 's/ /","/g' | sed 's/^/"/' | sed 's/$$/"/')],null)}'

# Whole experiment through Airflow: data -> training -> benchmark. STAGES="data benchmark" runs a subset.
airflow-trigger-full:
	$(AIRFLOW_ENV)/bin/airflow dags trigger arxiv_full_pipeline $(if $(STAGES),--conf '{"stages": [$(shell echo '$(STAGES)' | sed 's/ /","/g' | sed 's/^/"/' | sed 's/$$/"/')]}')

# 5-seed adapter study (configs/benchmark_adapter5_<run>.yaml). Each run writes to its own folder
# outputs/adapter5_<run>/ (benchmark/ results, default/ staged base embeddings); the `default`
# benchmark run supplies the bases (make bench-embed FAMILY=baselines first).
ADAPTER5_SRC ?= outputs/benchmark/default
ADAPTER5_OTHER_BASES ?= bow_svd tfidf_svd w2v_skipgram w2v_cbow
RUNS ?= protocols bases ablation efficiency

# Base embeddings are staged twice: as adapter input (default/) and as the raw reference
# (benchmark/), so the benchmark finds them current instead of recomputing them.
adapter-5seed-prep:
	@test -d "$(ADAPTER5_SRC)/embeddings" || { echo "No base embeddings in $(ADAPTER5_SRC); run make bench-embed FAMILY=baselines"; exit 1; }
	@for r in $(RUNS); do \
		dir=outputs/adapter5_$$r; \
		mkdir -p "$$dir/default/embeddings" "$$dir/benchmark/embeddings"; \
		for f in labels.npz labels.json; do [ -f "$$dir/default/$$f" ] || cp "$(ADAPTER5_SRC)/$$f" "$$dir/default/$$f"; done; \
		case $$r in bases) bases="$(ADAPTER5_OTHER_BASES)";; *) bases=minilm;; esac; \
		for b in $$bases; do \
			for d in default benchmark; do \
				[ -d "$$dir/$$d/embeddings/$$b" ] || cp -R "$(ADAPTER5_SRC)/embeddings/$$b" "$$dir/$$d/embeddings/$$b" || exit 1; \
			done; \
		done; \
	done

adapter-5seed: adapter-5seed-prep
	@for r in $(RUNS); do \
		widths="32 128 384"; [ "$$r" = bases ] && widths="32 128 512"; \
		$(UV) run --locked arxiv-mrl bench all --config configs/benchmark_adapter5_$$r.yaml --run-id adapter5_$$r $(ARGS) || exit 1; \
		$(UV) run --locked python -m arxiv_mrl.benchmark.consistency --config configs/benchmark_adapter5_$$r.yaml --run-id adapter5_$$r --widths $$widths || exit 1; \
	done
