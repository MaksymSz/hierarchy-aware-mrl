"""Combine per-cell JSONL results into ``results.parquet`` / ``results.csv`` and ``comparison.md``."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from arxiv_mrl.benchmark.runner import ResultSink

logger = logging.getLogger(__name__)

METRICS = (
    "test_macro_f1",
    "test_accuracy",
    "test_top3_accuracy",
    "test_group_accuracy",
    "test_balanced_accuracy",
    "val_score",
)
KEY = ["embedder", "reduction", "classifier", "dim"]


def _read_jsonl(directory: Path, prefix: str) -> list[dict[str, Any]]:
    return ResultSink._read(directory, prefix)


def load_results(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(successful cells, failed cells); a later ``ok`` record supersedes earlier failures."""
    rows = _read_jsonl(run_dir / "results", "cells")
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame, frame
    ok = frame[frame["status"] == "ok"].drop_duplicates("cell_id", keep="last").copy()
    failed = frame[(frame["status"] == "failed") & ~frame["cell_id"].isin(ok["cell_id"])]
    if "best_params" in ok:
        ok["best_params"] = ok["best_params"].map(lambda p: json.dumps(p, sort_keys=True))
    return ok.reset_index(drop=True), failed.drop_duplicates("cell_id", keep="last")


def load_retrieval(run_dir: Path) -> pd.DataFrame:
    frame = pd.DataFrame(_read_jsonl(run_dir / "results", "retrieval"))
    return frame.drop_duplicates(["embedder", "reduction", "dim"], keep="last") if len(frame) else frame


def summarize(ok: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over seeds for every (embedder, reduction, classifier, dim)."""
    metrics = [m for m in (*METRICS, "embed_latency_us_per_paper", "bytes_per_paper") if m in ok]
    grouped = ok.groupby(KEY, sort=True)[metrics]
    mean, std = grouped.mean(), grouped.std(ddof=0)
    out = mean.join(std, rsuffix="_std").reset_index()
    out["num_seeds"] = grouped.size().to_numpy()
    return out


def add_retention(summary: pd.DataFrame, metric: str = "test_macro_f1") -> pd.DataFrame:
    """Matryoshka retention: metric at width d divided by the metric at the widest width."""
    out = summary.copy()
    top = (
        out.sort_values("dim")
        .groupby(["embedder", "reduction", "classifier"])[metric]
        .transform("last")
    )
    out["retention"] = out[metric] / top
    return out


def d95(summary: pd.DataFrame) -> pd.DataFrame:
    """Smallest width keeping >= 95% of full-width macro-F1, per embedder/reduction/classifier."""
    kept = add_retention(summary)
    kept = kept[kept["retention"] >= 0.95]
    return (
        kept.groupby(["embedder", "reduction", "classifier"])["dim"].min().rename("d95").reset_index()
    )


def best_by_validation(summary: pd.DataFrame) -> pd.DataFrame:
    """For each embedder/width pick the classifier with the best *validation* score, report test."""
    idx = summary.groupby(["embedder", "reduction", "dim"])["val_score"].idxmax()
    cols = ["embedder", "reduction", "dim", "classifier", "val_score", "test_macro_f1",
            "test_accuracy", "test_group_accuracy"]
    return summary.loc[idx.dropna(), cols].reset_index(drop=True)


def classifier_spread(summary: pd.DataFrame) -> pd.DataFrame:
    """Max-min macro-F1 across classifiers: small spread = the embedding does the work."""
    grouped = summary.groupby(["embedder", "reduction", "dim"])["test_macro_f1"]
    out = pd.DataFrame({"best": grouped.max(), "worst": grouped.min()}).reset_index()
    out["spread"] = out["best"] - out["worst"]
    return out


def md_table(frame: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    if frame.empty:
        return "_no data_\n"
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    lines = [header, rule]
    for _, row in frame.iterrows():
        cells = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                cells.append("" if np.isnan(value) else floatfmt.format(value))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _pivot(summary: pd.DataFrame, value: str, classifier: str | None = None) -> pd.DataFrame:
    data = summary if classifier is None else summary[summary["classifier"] == classifier]
    data = data.assign(model=data["embedder"] + " / " + data["reduction"])
    wide = data.pivot_table(index="model", columns="dim", values=value, aggfunc="mean")
    wide.columns = [f"d{c}" for c in wide.columns]
    return wide.reset_index()


def build_report_markdown(
    summary: pd.DataFrame, failed: pd.DataFrame, retrieval: pd.DataFrame, run_name: str
) -> str:
    parts = [f"# Benchmark comparison: `{run_name}`\n"]
    seeds = int(summary["num_seeds"].max()) if len(summary) else 0
    parts.append(
        f"{len(summary)} (embedder, reduction, classifier, width) combinations, up to {seeds} "
        "seed(s) each; metrics are test-split means over seeds. Hyper-parameters were chosen on "
        "the validation split only.\n"
    )
    if len(summary) == 0:
        return "\n".join(parts + ["_No successful cells yet._\n"])

    top = summary.sort_values("test_macro_f1", ascending=False).head(15)
    leaderboard = top[["embedder", "reduction", "classifier", "dim", "test_macro_f1",
                       "test_accuracy", "test_top3_accuracy", "test_group_accuracy", "val_score"]]
    parts += ["## Top configurations by test macro-F1\n", md_table(leaderboard)]
    parts += ["## Classifier chosen on validation, per embedder and width\n",
              md_table(best_by_validation(summary))]
    for clf in sorted(summary["classifier"].unique()):
        parts += [f"## Macro-F1 by width: `{clf}`\n", md_table(_pivot(summary, "test_macro_f1", clf))]
    parts += ["## Matryoshka retention (macro-F1 at d / macro-F1 at widest d), mean over classifiers\n",
              md_table(_pivot(add_retention(summary), "retention"))]
    parts += ["## Smallest width keeping 95% of full-width macro-F1\n", md_table(d95(summary))]
    parts += ["## Classifier dependence (best - worst macro-F1 across classifiers)\n",
              md_table(_pivot(classifier_spread(summary), "spread"))]
    if len(retrieval):
        mrr = next((c for c in retrieval.columns if c.startswith("mrr@")), None)
        for column in ("precision@1", mrr):
            if column in retrieval:
                table = retrieval.assign(model=retrieval["embedder"] + " / " + retrieval["reduction"])
                wide = table.pivot_table(index="model", columns="dim", values=column)
                wide.columns = [f"d{c}" for c in wide.columns]
                parts += [f"## Retrieval {column} (test queries vs. train corpus)\n",
                          md_table(wide.reset_index())]
    if len(failed):
        parts += [f"## Failed cells ({len(failed)})\n",
                  md_table(failed[["cell_id", "error"]])]
    return "\n".join(parts)


def aggregate(run_dir: Path, run_name: str) -> dict[str, Path]:
    """Write ``results.csv`` (+ ``.parquet`` when pyarrow is available) and ``comparison.md``."""
    ok, failed = load_results(run_dir)
    retrieval = load_retrieval(run_dir)
    outputs: dict[str, Path] = {}
    run_dir.mkdir(parents=True, exist_ok=True)
    if ok.empty:
        logger.warning("No successful cells under %s; nothing to aggregate", run_dir)
        report = run_dir / "comparison.md"
        report.write_text(
            build_report_markdown(pd.DataFrame(), failed, retrieval, run_name), encoding="utf-8"
        )
        return {"comparison": report}

    summary = summarize(ok)
    ok.to_csv(run_dir / "results.csv", index=False)
    summary.to_csv(run_dir / "summary.csv", index=False)
    outputs["results_csv"], outputs["summary_csv"] = run_dir / "results.csv", run_dir / "summary.csv"
    try:
        ok.to_parquet(run_dir / "results.parquet", index=False)
        outputs["results_parquet"] = run_dir / "results.parquet"
    except ImportError:
        logger.warning("pyarrow not installed; wrote CSV only (`uv sync --group bench`)")
    report = run_dir / "comparison.md"
    report.write_text(build_report_markdown(summary, failed, retrieval, run_name), encoding="utf-8")
    outputs["comparison"] = report
    return outputs
