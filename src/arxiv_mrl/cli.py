"""Single CLI shared by console entry point, scripts, Make and Airflow."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import yaml

from arxiv_mrl.data.collector import ArxivCollector
from arxiv_mrl.data.preprocessing import preprocess
from arxiv_mrl.evaluation.evaluator import evaluate
from arxiv_mrl.training.trainer import Trainer
from arxiv_mrl.utils.config import load_config
from arxiv_mrl.utils.logging import configure_logging


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="arXiv MRL research pipeline scaffold")
    parser.add_argument("stage", choices=("validate", "collect", "preprocess", "train", "evaluate"))
    parser.add_argument(
        "--root", type=Path, default=Path.cwd(), help="Repository root with configs/"
    )
    parser.add_argument("--experiment", default="baseline", help="Name in configs/experiments/")
    parser.add_argument(
        "--validate-only", action="store_true", help="Validate config; no stage work"
    )
    parser.add_argument("--checkpoint", type=Path, help="Explicit checkpoint for future evaluation")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        config = load_config(root, args.experiment)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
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
        ArxivCollector(config.data).collect(root)
    elif args.stage == "preprocess":
        preprocess(config.data, root)
    elif args.stage == "train":
        Trainer(config).fit(root)
    elif args.stage == "evaluate":
        evaluate(config, root, args.checkpoint)
    return 0
