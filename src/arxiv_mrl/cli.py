"""Single CLI shared by console entry point, scripts, Make and Airflow."""

import argparse
import dataclasses
import logging
from collections.abc import Sequence
from pathlib import Path

import yaml

from arxiv_mrl.data.collector import ArxivCollector, merge_manifests
from arxiv_mrl.data.domains import AVAILABLE_DOMAINS
from arxiv_mrl.data.preprocessing import preprocess
from arxiv_mrl.evaluation.evaluator import evaluate
from arxiv_mrl.training.trainer import Trainer
from arxiv_mrl.utils.config import load_config
from arxiv_mrl.utils.logging import configure_logging


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="arXiv MRL research pipeline scaffold")
    parser.add_argument(
        "stage",
        choices=("validate", "collect", "merge", "preprocess", "train", "evaluate"),
    )
    parser.add_argument(
        "--root", type=Path, default=Path.cwd(), help="Repository root with configs/"
    )
    parser.add_argument("--experiment", default="baseline", help="Name in configs/experiments/")
    parser.add_argument(
        "--validate-only", action="store_true", help="Validate config; no stage work"
    )
    parser.add_argument("--checkpoint", type=Path, help="Explicit checkpoint for future evaluation")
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
    try:
        config = load_config(root, args.experiment)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))

    data_config = config.data
    if args.target_papers is not None:
        if args.target_papers <= 0:
            parser.error("--target-papers must be greater than 0")
        data_config = dataclasses.replace(data_config, target_papers=args.target_papers)

    configure_logging()
    if args.stage == "validate" or args.validate_only:
        print(
            f"Validated {config.experiment.name}: {config.experiment.representation}, "
            f"dimensions={config.experiment.active_dimensions}, "
            f"hierarchy_aware={config.experiment.hierarchy_aware}"
        )
        return 0
    logging.getLogger(__name__).info(
        "Requested stage=%s experiment=%s", args.stage, args.experiment
    )
    if args.stage == "collect":
        ArxivCollector(data_config).collect(
            root,
            target_papers=args.target_papers,
            step=args.step,
            domain=args.domain,
        )
    elif args.stage == "merge":
        domains = args.domains
        if not domains:
            parser.error("--domains is required for the 'merge' stage")
        merge_manifests(data_config, root, domains)
    elif args.stage == "preprocess":
        preprocess(data_config, root, step=args.step)
    elif args.stage == "train":
        Trainer(config).fit(root)
    elif args.stage == "evaluate":
        evaluate(config, root, args.checkpoint)
    return 0
