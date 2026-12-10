"""Custom metrics (plan E4): toy cases with known answers, plus an end-to-end run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_benchmark import (
    NUM_CLASSES,
    _embeddings_for_three_models,
    small_config,
)

from arxiv_mrl.benchmark.aggregate import load_results
from arxiv_mrl.benchmark.custom_metrics import (
    aurc,
    build_curves,
    classifier_dependence,
    compute_custom_metrics,
    cross_list_accuracy,
    cross_list_sets,
    hace,
    pareto_flags,
    retention,
    smallest_width_reaching,
    taxonomy_alignment,
    taxonomy_weighted_accuracy,
    tree_distance_matrix,
    twa_chance,
    twa_skill,
)
from arxiv_mrl.benchmark.data import save_cached_targets
from arxiv_mrl.benchmark.runner import run_benchmark

PARENTS: dict[str, str | None] = {
    "g:cs": None,
    "g:math": None,
    "cs.LG": "g:cs",
    "cs.CV": "g:cs",
    "math.NT": "g:math",
}


def test_tree_distance_counts_edges_through_the_lowest_common_ancestor() -> None:
    dist, max_dist = tree_distance_matrix(["cs.LG", "cs.CV", "math.NT"], PARENTS)
    assert dist[0, 1] == 2  # siblings under g:cs
    assert dist[0, 2] == 4  # different groups
    assert max_dist == 4
    assert (dist == dist.T).all() and (np.diag(dist) == 0).all()


def test_unknown_categories_are_maximally_distant() -> None:
    dist, max_dist = tree_distance_matrix(["cs.LG", "cs.CV", "ghost"], PARENTS)
    assert dist[0, 2] == dist[1, 2] == max_dist and dist[2, 2] == 0


def test_taxonomy_weighted_accuracy_gives_partial_credit() -> None:
    dist, max_dist = tree_distance_matrix(["cs.LG", "cs.CV", "math.NT"], PARENTS)
    y = np.array([0, 0, 0, 0])
    assert taxonomy_weighted_accuracy(y, y, dist, max_dist) == 1.0
    # one sibling miss (distance 2) and one cross-group miss (distance 4), two exact:
    pred = np.array([0, 1, 2, 0])
    assert taxonomy_weighted_accuracy(y, pred, dist, max_dist) == pytest.approx(1 - 6 / 4 / 4)
    # the cross-group miss is strictly worse than a sibling miss at equal accuracy
    sibling = taxonomy_weighted_accuracy(y, np.array([1, 1, 1, 1]), dist, max_dist)
    far = taxonomy_weighted_accuracy(y, np.array([2, 2, 2, 2]), dist, max_dist)
    assert sibling > far == 0.0


def test_cross_list_accuracy_credits_secondary_categories() -> None:
    index = {"a": 0, "b": 1, "c": 2}
    allowed = cross_list_sets([["a", "b"], ["a"], ["c", "zzz"]], index)
    assert allowed == [frozenset({0, 1}), frozenset({0}), frozenset({2})]
    y_true = np.array([0, 0, 2])
    y_pred = np.array([1, 2, 2])
    assert cross_list_accuracy(y_true, y_pred, allowed) == pytest.approx(2 / 3)
    assert float((y_true == y_pred).mean()) == pytest.approx(1 / 3)  # gap = 1/3


def test_retention_aurc_and_d95_on_a_known_curve() -> None:
    dims = [32, 64, 128]
    assert retention([0.5, 0.75, 1.0]).tolist() == [0.5, 0.75, 1.0]
    assert aurc(dims, [0.5, 0.75, 1.0]) == pytest.approx(0.75)
    assert aurc(dims, [0.9, 0.9, 0.9]) == pytest.approx(1.0)
    assert smallest_width_reaching(dims, [0.5, 0.97, 1.0]) == 64
    assert smallest_width_reaching(dims, [0.5, 0.6, 1.0]) == 128
    assert np.isnan(aurc([32], [0.5]))
    assert np.isnan(smallest_width_reaching([32, 64], [0.0, 0.0]))


def test_retention_is_capped_so_a_narrow_win_is_not_rewarded() -> None:
    assert retention([1.2, 1.0]).tolist() == [1.0, 1.0]
    assert aurc([32, 64], [1.2, 1.0]) == pytest.approx(1.0)


def test_twa_skill_is_zero_at_chance_and_one_when_exact() -> None:
    dist = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 2.0], [2.0, 2.0, 0.0]])
    y_true = np.array([0, 1, 2])
    chance = twa_chance(y_true, dist, 2.0)
    assert chance == pytest.approx(1 - (1.0 + 1.0 + 4 / 3) / 3 / 2)
    assert twa_skill(chance, chance) == pytest.approx(0.0)
    assert twa_skill(1.0, chance) == pytest.approx(1.0)
    assert np.isnan(twa_skill(0.5, 1.0))


def test_hace_rewards_staying_good_and_being_good() -> None:
    dims = [32, 64, 128]
    robust = hace(dims, [0.8, 0.85, 0.9])
    fragile = hace(dims, [0.1, 0.4, 0.9])
    weak = hace(dims, [0.4, 0.42, 0.45])
    assert robust > fragile
    assert robust > weak
    assert hace(dims, [1.0, 1.0, 1.0]) == pytest.approx(1.0)


def _summary_frame() -> pd.DataFrame:
    rows = []
    for embedder, f1s in (("a", [0.30, 0.40, 0.50]), ("b", [0.10, 0.30, 0.50])):
        for dim, f1 in zip([32, 64, 128], f1s, strict=True):
            for classifier, delta in (("logreg", 0.0), ("mlp", 0.05), ("knn", -0.05)):
                rows.append(
                    {
                        "embedder": embedder,
                        "reduction": "prefix",
                        "classifier": classifier,
                        "dim": dim,
                        "test_macro_f1": f1 + delta,
                        "twa": 0.5 + (f1 + delta) / 2,
                        "twa_skill": f1 + delta,
                        "bytes_per_paper": dim * 4,
                    }
                )
    return pd.DataFrame(rows)


def test_curves_rank_the_more_compression_robust_embedder_first() -> None:
    curves = build_curves(_summary_frame())
    logreg = curves[curves["classifier"] == "logreg"].set_index("embedder")
    assert logreg.loc["a", "aurc_f1"] > logreg.loc["b", "aurc_f1"]
    assert logreg.loc["a", "hace"] > logreg.loc["b", "hace"]
    assert logreg.loc["a", "max_dim"] == 128 and logreg.loc["a", "f1_max"] == pytest.approx(0.5)


def test_classifier_dependence_and_linear_probe_gap() -> None:
    cdi = classifier_dependence(_summary_frame())
    row = cdi[(cdi["embedder"] == "a") & (cdi["dim"] == 32)].iloc[0]
    assert row["best"] == pytest.approx(0.35) and row["worst"] == pytest.approx(0.25)
    assert row["cdi"] == pytest.approx(0.10 / 0.35)
    assert row["linear_probe_gap"] == pytest.approx(0.05)


def test_pareto_flags_mark_the_non_dominated_points() -> None:
    #           bytes  score
    flags = pareto_flags([128, 256, 256, 512, 512], [0.30, 0.40, 0.35, 0.40, 0.50])
    assert flags == [True, True, False, False, True]
    assert pareto_flags([1], [float("nan")]) == [False]


def test_taxonomy_alignment_is_positive_when_geometry_follows_the_tree() -> None:
    rng = np.random.default_rng(0)
    # Categories 0,1 share group 0 and sit close together; category 2 is another group, far away.
    centers = np.array([[1.0, 0.0, 0.0], [0.9, 0.3, 0.0], [0.0, 0.0, 1.0]])
    y = np.repeat([0, 1, 2], 30)
    x = centers[y] + 0.05 * rng.normal(size=(y.size, 3))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    dist = np.array([[0.0, 2.0, 4.0], [2.0, 0.0, 4.0], [4.0, 4.0, 0.0]])
    scores = taxonomy_alignment(x, y, np.array([0, 0, 1])[y], dist)
    assert scores["tas_spearman"] > 0.5
    assert scores["silhouette_group"] > 0.3 and scores["silhouette_category"] > 0.3
    # shuffled labels destroy the alignment
    shuffled = taxonomy_alignment(x, rng.permutation(y), np.array([0, 0, 1])[y], dist)
    assert shuffled["silhouette_category"] < scores["silhouette_category"]


def test_taxonomy_alignment_degrades_gracefully_on_degenerate_input() -> None:
    x = np.eye(4, dtype=np.float32)[:2]
    scores = taxonomy_alignment(x, np.array([0, 0]), np.array([0, 0]), np.zeros((1, 1)))
    assert all(np.isnan(v) for v in scores.values())


def _project_files(tmp_path: Path, test_categories: np.ndarray) -> tuple[Path, Path]:
    """A taxonomy over cat0..cat5 (two groups of three) and a manifest with cross-listing."""
    nodes = [{"id": "g:a", "level": "group", "parent": None}]
    nodes.append({"id": "g:b", "level": "group", "parent": None})
    for i in range(NUM_CLASSES):
        nodes.append({"id": f"cat{i}", "level": "category", "parent": "g:a" if i < 3 else "g:b"})
    taxonomy = tmp_path / "taxonomy.json"
    taxonomy.write_text(json.dumps({"source": "t", "version": "1", "nodes": nodes}))
    processed = tmp_path / "processed"
    processed.mkdir()
    rows = []
    for y in test_categories:
        listed = [f"cat{y}"] + ([f"cat{(y + 1) % 3}"] if y < 3 else [])  # group-a papers cross-list
        rows.append({"split": "test", "primary_category": f"cat{y}", "categories": listed})
    pd.DataFrame(rows).to_pickle(processed / "manifest.pkl")
    return processed, taxonomy


def test_end_to_end_tables_are_consistent(tmp_path: Path) -> None:
    cfg = small_config(dimensions=[16, 32, 64], seeds=[0, 1])
    data, sets = _embeddings_for_three_models()
    run_benchmark(cfg, tmp_path, data=data, embeddings=sets)
    run_dir = cfg.run_dir(tmp_path)
    save_cached_targets(run_dir, data)
    processed, taxonomy = _project_files(tmp_path, data.test.category)

    tables = compute_custom_metrics(
        cfg,
        run_dir=run_dir,
        processed_dir=processed,
        taxonomy_file=taxonomy,
        with_alignment=False,
    )
    ok, _ = load_results(run_dir)
    cells = tables["custom_cells"].merge(ok, on="cell_id")
    assert len(cells) == len(ok)
    assert (cells["twa"] >= cells["test_accuracy"] - 1e-9).all()
    assert (cells["ambiguity_gap"] >= -1e-9).all() and (cells["cla"] <= 1.0).all()
    assert (cells["ambiguity_gap"] > 0).any()  # the manifest really does cross-list
    curves = tables["custom_curves"]
    assert curves["hace"].between(0, 1).all()
    assert (curves["max_dim"] == 64).all() and (curves["min_dim"] == 16).all()
    assert tables["custom_summary"]["pareto_f1_vs_bytes"].any()
    assert (run_dir / "custom_metrics.md").read_text().startswith("# Custom metrics")
    for name in ("custom_cells", "custom_curves", "custom_cdi", "custom_summary"):
        assert (run_dir / f"{name}.csv").is_file()
    best = curves.sort_values("hace", ascending=False).iloc[0]
    assert best["embedder"] == "emb_a"


def test_end_to_end_alignment_table(tmp_path: Path) -> None:
    from arxiv_mrl.benchmark.embedding_store import save_embedding_set

    cfg = small_config(dimensions=[16, 32], seeds=[0])
    data, sets = _embeddings_for_three_models()
    run_benchmark(cfg, tmp_path, data=data, embeddings=sets)
    run_dir = cfg.run_dir(tmp_path)
    save_cached_targets(run_dir, data)
    for es in sets.values():
        save_embedding_set(run_dir, es, "fp", {})
    processed, taxonomy = _project_files(tmp_path, data.test.category)
    tables = compute_custom_metrics(
        cfg, run_dir=run_dir, processed_dir=processed, taxonomy_file=taxonomy
    )
    alignment = tables["custom_alignment"]
    assert {"tas_spearman", "silhouette_group", "silhouette_category"} <= set(alignment.columns)
    assert set(alignment["embedder"]) == {"emb_a", "emb_b", "emb_c"}
    assert set(alignment[alignment["embedder"] == "emb_a"]["reduction"]) == {"prefix"}
    assert set(alignment[alignment["embedder"] == "emb_b"]["reduction"]) == {"prefix", "pca"}


def test_metrics_fail_clearly_without_a_finished_run(tmp_path: Path) -> None:
    cfg = small_config()
    processed, taxonomy = _project_files(tmp_path, np.array([0, 1]))
    with pytest.raises(FileNotFoundError, match="run-cells"):
        compute_custom_metrics(
            cfg,
            run_dir=cfg.run_dir(tmp_path),
            processed_dir=processed,
            taxonomy_file=taxonomy,
        )
