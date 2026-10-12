"""Collection entry point through the shared CLI."""

import sys

from arxiv_mrl.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["collect", *sys.argv[1:]]))
