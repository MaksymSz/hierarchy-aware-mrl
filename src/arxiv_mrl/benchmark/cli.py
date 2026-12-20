"""``arxiv-mrl bench <action>``: plan, embed, run-cells, metrics, aggregate, significance, report, all."""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from arxiv_mrl.benchmark.config import BenchmarkConfig, load_benchmark_config
from arxiv_mrl.benchmark.grid import (
    parse_shard,
    plan_cells,
    read_native_dims,
    read_native_nested,
    write_plan,
)

if TYPE_CHECKING:
    from arxiv_mrl.utils.config import ProjectConfig

logger = logging.getLogger(__name__)

ACTIONS = ("plan", "embed", "run-cells", "metrics", "aggregate", "significance", "report", "all")
FAMILIES = ("all", "baselines", "encoders", "adapters")


def _plan(cfg: BenchmarkConfig, root: Path) -> int:
    run_dir = cfg.run_dir(root)
    cells, skipped = plan_cells(cfg, read_native_dims(run_dir, cfg), read_native_nested(run_dir, cfg))
    write_plan(run_dir / "plan.json", cells, skipped, cfg)
    per_embedder = Counter((c.embedder, c.reduction) for c in cells)
    print(f"Run '{cfg.run_name}': {len(cells)} cells, {len(skipped)} width(s) skipped")
    for (embedder, reduction), count in sorted(per_embedder.items()):
        print(f"  {embedder:<22} {reduction:<7} {count:>5} cells")
    print(f"Plan written to {run_dir / 'plan.json'}")
    return 0


def _embed(
    cfg: BenchmarkConfig, project: ProjectConfig, root: Path, family: str, force: bool, strict: bool
) -> int:
    from arxiv_mrl.benchmark.embedding_store import build_embedding_set

    run_dir = cfg.run_dir(root)
    failures = 0
    for spec in cfg.embedders:
        if family != "all" and spec.family != family:
            continue
        try:
            es = build_embedding_set(spec, project, root, run_dir, force=force)
            print(f"{spec.label}: {es.dim}-d, nested={es.nested}")
        except FileNotFoundError as exc:
            logger.warning("[%s] skipped: %s", spec.label, exc)
            failures += 1 if strict else 0
    return 1 if failures else 0


def _mlflow_uri(project: ProjectConfig, root: Path) -> str:
    return (root / project.training.output_dir / "mlruns").resolve().as_uri()


def _run_cells(
    cfg: BenchmarkConfig,
    project: ProjectConfig,
    root: Path,
    shard: str | None,
    cell_ids: list[str] | None,
    fail_fast: bool,
    tuning: str | None,
) -> int:
    from arxiv_mrl.benchmark.data import load_benchmark_data
    from arxiv_mrl.benchmark.runner import run_benchmark

    run_dir = cfg.run_dir(root)
    data = load_benchmark_data(project, root, run_dir)
    uri = _mlflow_uri(project, root)
    summary = run_benchmark(
        cfg,
        root,
        data=data,
        shard=parse_shard(shard) if shard else (0, 1),
        only_cells=set(cell_ids) if cell_ids else None,
        fail_fast=fail_fast,
        tuning_method=tuning,
        mlflow_uri=uri,
    )
    print(
        f"completed={summary.completed} failed={summary.failed} "
        f"already_done={summary.already_done} missing_embeddings={summary.missing_embeddings}"
    )
    nothing_ran = summary.attempted == 0 and bool(summary.missing_embeddings)
    return 1 if summary.failed or nothing_ran else 0


def _metrics(cfg: BenchmarkConfig, project: ProjectConfig, root: Path) -> int:
    from arxiv_mrl.benchmark.custom_metrics import compute_custom_metrics

    run_dir = cfg.run_dir(root)
    tables = compute_custom_metrics(
        cfg,
        run_dir=run_dir,
        processed_dir=root / project.data.processed_dir,
        taxonomy_file=root / project.data.taxonomy_file,
    )
    for name in tables:
        print(f"{name}: {run_dir / f'{name}.csv'}")
    print(f"custom_metrics: {run_dir / 'custom_metrics.md'}")
    return 0


def _aggregate(cfg: BenchmarkConfig, root: Path) -> int:
    from arxiv_mrl.benchmark.aggregate import aggregate

    for name, path in aggregate(cfg.run_dir(root), cfg.run_name).items():
        print(f"{name}: {path}")
    return 0


def _significance(cfg: BenchmarkConfig, root: Path) -> int:
    from arxiv_mrl.benchmark.aggregate import load_results
    from arxiv_mrl.benchmark.significance import write_significance

    ok, _ = load_results(cfg.run_dir(root))
    if ok.empty:
        print("No successful cells yet; run `bench run-cells` first")
        return 1
    print(f"significance report: {write_significance(ok, cfg.run_dir(root))}")
    return 0


def _report(cfg: BenchmarkConfig, project: ProjectConfig, root: Path) -> int:
    from arxiv_mrl.benchmark.report import render_report
    from arxiv_mrl.benchmark.tracking import MlflowLogger

    run_dir = cfg.run_dir(root)
    for path in render_report(run_dir):
        print(f"figure: {path}")
    tracker = MlflowLogger(cfg.mlflow_experiment, _mlflow_uri(project, root), enabled=cfg.tracking)
    try:
        tracker.log_report(run_dir, run_name=cfg.run_name)
    finally:
        tracker.close()
    return 0


def bench_main(
    action: str,
    *,
    root: Path,
    project: ProjectConfig,
    config_path: Path | None,
    family: str = "all",
    shard: str | None = None,
    cell_ids: list[str] | None = None,
    fail_fast: bool = False,
    tuning: str | None = None,
    force: bool = False,
    strict: bool = False,
    run_root: str | None = None,
) -> int:
    if action not in ACTIONS:
        raise ValueError(f"Unknown bench action {action!r}; choose from {ACTIONS}")
    if family not in FAMILIES:
        raise ValueError(f"--family must be one of {FAMILIES}")
    cfg = load_benchmark_config(root, config_path, run_root)
    if action == "plan":
        return _plan(cfg, root)
    if action == "embed":
        return _embed(cfg, project, root, family, force, strict)
    if action == "run-cells":
        return _run_cells(cfg, project, root, shard, cell_ids, fail_fast, tuning)
    if action == "metrics":
        return _metrics(cfg, project, root)
    if action == "aggregate":
        return _aggregate(cfg, root)
    if action == "significance":
        return _significance(cfg, root)
    if action == "report":
        return _report(cfg, project, root)
    for step in (
        lambda: _embed(cfg, project, root, "all", force, strict),
        lambda: _run_cells(cfg, project, root, shard, cell_ids, fail_fast, tuning),
        lambda: _metrics(cfg, project, root),
        lambda: _aggregate(cfg, root),
        lambda: _significance(cfg, root),
        lambda: _report(cfg, project, root),
    ):
        code = step()
        if code:
            return code
    return 0
