"""Compatibility entry point; prefer `make` or the installed arxiv-mrl command."""

from arxiv_mrl.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
