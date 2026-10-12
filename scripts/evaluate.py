"""Evaluation entry point through the shared CLI."""

import sys

from arxiv_mrl.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["evaluate", *sys.argv[1:]]))
