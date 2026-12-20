"""`bench embed` entry point that is safe for trained-encoder checkpoints on macOS.

Usage: python scripts/bench_embed.py --family encoders --config configs/benchmark.yaml --run-id ID
"""

import sys

import torch  # noqa: F401

from arxiv_mrl.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["bench", "embed", *sys.argv[1:]]))
