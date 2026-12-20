"""Single CLI shared by console entry point, scripts, Make and Airflow."""

import argparse
import dataclasses
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from arxiv_mrl.data.collector import ArxivCollector, merge_manifests
from arxiv_mrl.data.domains import AVAILABLE_DOMAINS
from arxiv_mrl.data.eda import generate_eda_report
from arxiv_mrl.data.fingerprint import fingerprint
from arxiv_mrl.data.preprocessing import preprocess
from arxiv_mrl.data.validation import run_validation_cli
from arxiv_mrl.embeddings.registry import EMBEDDERS
from arxiv_mrl.evaluation.evaluator import evaluate
from arxiv_mrl.training.pretrain import Pretrainer, find_latest_pretrain_checkpoint
from arxiv_mrl.training.trainer import Trainer
from arxiv_mrl.utils.config import load_config
from arxiv_mrl.utils.logging import configure_logging
from arxiv_mrl.utils.runs import resolve_run_id
from arxiv_mrl.utils.tracking import log_data_run


def _load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


DATA_COMMANDS = ("collect", "merge", "preprocess", "validate-data", "eda")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="arXiv MRL research pipeline scaffold")
    parser.add_argument(
        "cmd",
        metavar="stage",
        choices=(
            "validate",
            "collect",
            "merge",
            "preprocess",
            "pretrain",
            "train",
            "evaluate",
            "validate-data",
            "eda",
            "bench",
        ),
        help="Pipeline command or stage to execute",
    )
    parser.add_argument(
        "action",
        nargs="?",
        default=None,
        help=(
            "'bench' only: plan | embed | run-cells | metrics | aggregate | significance | "
            "report | all"
        ),
    )
    parser.add_argument(
        "--stage",
        choices=("raw", "processed"),
        default="processed",
        help="Target data stage for 'validate-data' (raw or processed)",
    )
    parser.add_argument(
        "--root", type=Path, default=Path.cwd(), help="Repository root with configs/"
    )
    parser.add_argument(
        "--experiment",
        default=None,
        help="Name in configs/experiments/ (default baseline; ignored by the data stages)",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="'eda' and 'bench': results go to outputs/<run-id>/ (default: newest run folder, "
        "or a new one; 'new' forces a fresh timestamped folder)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override the experiment's model config (name in configs/, e.g. model_transformer)",
    )
    parser.add_argument(
        "--validate-only", action="store_true", help="Validate config; no stage work"
    )
    parser.add_argument(
        "--init-from",
        metavar="CKPT|latest",
        default=None,
        help="'train' only: start the encoder from a contrastive pre-training checkpoint "
        "('latest' = newest pretrain run of this experiment)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Explicit checkpoint for 'evaluate' (default: newest run of the experiment)",
    )
    parser.add_argument(
        "--pretrained",
        metavar="CKPT|latest",
        default=None,
        help="'evaluate' only: score a contrastively pre-trained backbone with linear probes "
        "('latest' = newest pretrain run of this experiment)",
    )
    parser.add_argument(
        "--embedder",
        choices=EMBEDDERS,
        default=None,
        help="'evaluate' only: score a baseline embedder instead of a trained checkpoint",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="'bench' only: benchmark grid config (default configs/benchmark.yaml)",
    )
    parser.add_argument(
        "--family",
        choices=("all", "baselines", "encoders"),
        default="all",
        help="'bench embed' only: baseline embedders, trained-encoder checkpoints, or both",
    )
    parser.add_argument(
        "--shard",
        default=None,
        metavar="I/N",
        help="'bench run-cells' only: run shard I of N (whole embedder groups, for parallel jobs)",
    )
    parser.add_argument(
        "--cell-id",
        action="append",
        default=None,
        help="'bench run-cells' only: run just this cell id (repeatable)",
    )
    parser.add_argument(
        "--tuning",
        choices=("none", "grid", "random"),
        default=None,
        help="'bench run-cells' only: override tuning.method from the benchmark config",
    )
    parser.add_argument(
        "--fail-fast", action="store_true", help="'bench run-cells' only: stop at the first error"
    )
    parser.add_argument(
        "--force", action="store_true", help="'bench embed' only: recompute cached embeddings"
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="'bench embed' only: fail when a checkpoint embedder has no trained run",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="'evaluate' only: skip writing the evaluation plots",
    )
    parser.add_argument(
        "--target-papers",
        type=int,
        default=None,
        help="Dynamic override for target_papers (useful for fast verification & tests)",
    )
    parser.add_argument(
        "--step",
        choices=(
            "all",
            "harvest",
            "clean",
            "manifest",
            "dedup",
            "split",
            "vocab",
            "labels",
            "tensors",
            "views",
            "weights",
        ),
        default="all",
        help="Granular collection or preprocessing step to execute (for pipeline visualization)",
    )
    parser.add_argument(
        "--domain",
        metavar="DOMAIN",
        default=None,
        help=(
            "arXiv domain to harvest (e.g. cs, math, physics, cs.LG).  "
            "When set, data is stored in domain-scoped subdirectories.  "
            f"Available domains: {', '.join(AVAILABLE_DOMAINS)}"
        ),
    )
    parser.add_argument(
        "--domains",
        metavar="DOMAIN",
        nargs="+",
        default=None,
        help="List of domains to merge (used with the 'merge' stage).",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    data_only = args.cmd in DATA_COMMANDS and not args.validate_only
    experiment = args.experiment or (None if data_only else "baseline")
    try:
        config = load_config(root, experiment, args.model)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))

    data_config = config.data
    if args.target_papers is not None:
        if args.target_papers <= 0:
            parser.error("--target-papers must be greater than 0")
        data_config = dataclasses.replace(data_config, target_papers=args.target_papers)

    configure_logging()
    cmd = args.cmd
    run_root = None
    if cmd in ("eda", "bench"):
        output_dir = config.training.output_dir
        run_root = f"{output_dir}/{resolve_run_id(root, output_dir, args.run_id)}"
        logging.getLogger(__name__).info("Run folder: %s", run_root)

    if cmd == "validate" or args.validate_only:
        print(
            f"Validated {config.experiment.name}: {config.experiment.representation}, "
            f"dimensions={config.experiment.active_dimensions}, "
            f"hierarchy_aware={config.experiment.hierarchy_aware}"
        )
        return 0

    logging.getLogger(__name__).info("Requested cmd=%s experiment=%s", cmd, experiment)

    if cmd == "collect":
        ArxivCollector(data_config).collect(
            root,
            target_papers=args.target_papers,
            step=args.step,
            domain=args.domain,
        )
    elif cmd == "merge":
        domains = args.domains
        if not domains:
            parser.error("--domains is required for the 'merge' stage")
        merge_manifests(data_config, root, domains)
    elif cmd == "preprocess":
        preprocess(data_config, root, step=args.step)
        if args.step == "all":
            log_data_run(root, config)
    elif cmd == "validate-data":
        tax_path = root / data_config.taxonomy_file
        tax_cats: set[str] | None = None
        if tax_path.exists():
            from arxiv_mrl.data.categories import _BARE_ARCHIVES, ALIAS_MAP, LEGACY_MAP
            from arxiv_mrl.data.taxonomy import Taxonomy

            tax = Taxonomy.from_json(tax_path)
            tax_cats = (
                tax.categories | set(ALIAS_MAP.keys()) | set(LEGACY_MAP.keys()) | _BARE_ARCHIVES
            )
        if args.stage == "raw":
            raw_path = root / data_config.raw_dir / "manifest.jsonl"
            if not raw_path.exists():
                parser.error(f"Raw manifest not found: {raw_path}")
            records = _load_records(raw_path)
            return run_validation_cli("raw", records, taxonomy_categories=tax_cats)
        else:
            proc_path = root / data_config.processed_dir / "manifest.jsonl"
            if not proc_path.exists():
                parser.error(f"Processed manifest not found: {proc_path}")
            records = _load_records(proc_path)
            cr_path = root / data_config.processed_dir / "cleaning_report.json"
            proc_tax_cats = tax_cats
            if proc_tax_cats is not None:
                from arxiv_mrl.data.categories import synthetic_other_categories

                proc_tax_cats = proc_tax_cats | synthetic_other_categories(tax.categories)
            return run_validation_cli(
                "processed",
                records,
                expected_ratios=data_config.split_ratios,
                taxonomy_categories=proc_tax_cats,
                cleaning_report_path=cr_path if cr_path.exists() else None,
            )
    elif cmd == "eda":
        proc_path = root / data_config.processed_dir / "manifest.jsonl"
        if not proc_path.exists():
            proc_path = root / data_config.raw_dir / "manifest.jsonl"
        if not proc_path.exists():
            parser.error(
                f"No manifest found in {data_config.processed_dir} or {data_config.raw_dir}"
            )
        records = _load_records(proc_path)
        cr_path = root / data_config.processed_dir / "cleaning_report.json"
        cleaning_report: dict[str, Any] = {}
        if cr_path.exists():
            with cr_path.open(encoding="utf-8") as fh:
                cleaning_report = json.load(fh)

        views_tokens: dict[str, list[list[str]]] = {}
        views_dir = root / data_config.processed_dir / "views"
        if views_dir.exists():
            for pfile in views_dir.glob("*.parquet"):
                view_name = pfile.stem
                df_v = pd.read_parquet(pfile)
                if "tokens" in df_v.columns:
                    views_tokens[view_name] = [list(tl) for tl in df_v["tokens"]]

        if not views_tokens:
            from arxiv_mrl.data.tokenization import TokenizerConfig, tokenize

            t_cfg = TokenizerConfig()
            raw_toks = [tokenize(str(r.get("abstract", "")), t_cfg) for r in records]
            views_tokens["raw"] = raw_toks
            views_tokens["neural"] = [[t.lower() for t in doc] for doc in raw_toks]
            views_tokens["sparse"] = [[t.lower() for t in doc if t.isalpha()] for doc in raw_toks]

        fp = fingerprint([proc_path], data_config)
        out_dir = root / run_root / "eda"
        generate_eda_report(
            records=records,
            cleaning_report=cleaning_report,
            views_tokens=views_tokens,
            output_dir=out_dir,
            dataset_fingerprint=fp,
        )
        print(f"EDA report generated at: {out_dir / 'index.md'}")
        return 0
    elif cmd == "pretrain":
        print(f"Best pre-training checkpoint: {Pretrainer(config).fit(root)}")
    elif cmd == "train":
        init_from: Path | None = None
        if args.init_from == "latest":
            init_from = find_latest_pretrain_checkpoint(root, config)
        elif args.init_from:
            init_from = Path(args.init_from)
        best = Trainer(config).fit(root, init_from=init_from)
        print(f"Best checkpoint: {best}")
    elif cmd == "bench":
        from arxiv_mrl.benchmark.cli import ACTIONS, bench_main

        if args.action not in ACTIONS:
            parser.error(f"bench needs an action: {', '.join(ACTIONS)}")
        return bench_main(
            args.action,
            root=root,
            project=config,
            config_path=args.config,
            family=args.family,
            shard=args.shard,
            cell_ids=args.cell_id,
            fail_fast=args.fail_fast,
            tuning=args.tuning,
            force=args.force,
            strict=args.strict,
            run_root=run_root,
        )
    elif cmd == "evaluate":
        metrics = evaluate(
            config,
            root,
            args.checkpoint,
            args.embedder,
            plots=False if args.no_plots else None,
            pretrained=args.pretrained,
        )
        print(f"Metrics written to: {metrics}")
    return 0
