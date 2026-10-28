"""Figures for the benchmark: macro-F1 vs width per classifier, and the mean-rank chart."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from arxiv_mrl.benchmark.aggregate import load_results, summarize

logger = logging.getLogger(__name__)


def render_report(run_dir: Path) -> list[Path]:
    """Write PNG figures under ``<run_dir>/figures`` and return their paths."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    ok, _ = load_results(run_dir)
    if ok.empty:
        logger.warning("No successful cells under %s; no figures drawn", run_dir)
        return []
    summary = summarize(ok)
    summary["model"] = summary["embedder"] + " / " + summary["reduction"]
    out_dir = run_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    classifiers = sorted(summary["classifier"].unique())
    cols = min(3, len(classifiers))
    rows = -(-len(classifiers) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.8 * rows), squeeze=False, sharey=True)
    for ax, clf in zip(axes.ravel(), classifiers, strict=False):
        for model, part in summary[summary["classifier"] == clf].groupby("model"):
            part = part.sort_values("dim")
            ax.errorbar(part["dim"], part["test_macro_f1"], yerr=part.get("test_macro_f1_std"),
                        marker="o", label=model, capsize=2)
        ax.set_xscale("log", base=2)
        ax.set_title(clf)
        ax.set_xlabel("embedding width d")
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(classifiers):]:
        ax.set_visible(False)
    axes[0][0].set_ylabel("test macro-F1")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path = out_dir / "macro_f1_vs_dim.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    sig_path = run_dir / "significance.json"
    if sig_path.is_file():
        sig = json.loads(sig_path.read_text(encoding="utf-8"))
        if sig.get("status") == "ok":
            ranks = pd.Series(sig["mean_ranks"]).sort_values(ascending=False)
            fig, ax = plt.subplots(figsize=(7, 0.45 * len(ranks) + 1.5))
            ax.barh(ranks.index, ranks.to_numpy())
            ax.set_xlabel(
                f"mean rank (1 = best); Nemenyi CD = {sig['nemenyi_critical_difference']:.2f}"
            )
            fig.tight_layout()
            path = out_dir / "mean_ranks.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            written.append(path)
    return written
