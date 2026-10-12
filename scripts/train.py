"""Training entry point through the shared CLI."""

import sys

from arxiv_mrl.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
