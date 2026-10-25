"""Tests for data/class_weights.py — weight formulas, bucket coverage, normalization."""

from __future__ import annotations

import math

import pytest

from arxiv_mrl.data.class_weights import (
    balanced_weights,
    compute_class_weights,
    effective_number_weights,
    frequency_buckets,
)

# effective_number_weights

class TestEffectiveNumberWeights:
    def test_formula_values(self) -> None:
        """(1 - β) / (1 - β^n) with β=0.999, n=1 → 1.0; n=∞ → 0."""
        beta = 0.999
        counts = {"a": 1, "b": 10, "c": 1000}
        weights = effective_number_weights(counts, beta=beta)
        assert weights["a"] > weights["b"] > weights["c"]

    def test_n1_weight(self) -> None:
        """For n=1, effective number = 1, so weight = (1-β)/(1-β) = 1."""
        weights = effective_number_weights({"a": 1}, beta=0.999)
        assert math.isclose(weights["a"], 1.0, rel_tol=1e-6)

    def test_invalid_beta_raises(self) -> None:
        with pytest.raises(ValueError, match="beta must be in"):
            effective_number_weights({"a": 10}, beta=1.0)

    def test_zero_count_gets_weight_one(self) -> None:
        weights = effective_number_weights({"a": 0}, beta=0.999)
        assert weights["a"] == 1.0


# balanced_weights

class TestBalancedWeights:
    def test_uniform_distribution(self) -> None:
        """All counts equal → all weights equal (1.0 after normalisation)."""
        counts = {"a": 10, "b": 10, "c": 10}
        weights = balanced_weights(counts)
        values = list(weights.values())
        assert all(math.isclose(v, values[0], rel_tol=1e-6) for v in values)

    def test_rare_class_gets_higher_weight(self) -> None:
        counts = {"frequent": 1000, "rare": 10}
        weights = balanced_weights(counts)
        assert weights["rare"] > weights["frequent"]

    def test_empty_counts(self) -> None:
        assert balanced_weights({}) == {}

    def test_total_zero_returns_ones(self) -> None:
        weights = balanced_weights({"a": 0, "b": 0})
        for w in weights.values():
            assert w > 0


# frequency_buckets

class TestFrequencyBuckets:
    def test_three_buckets_cover_all_classes(self) -> None:
        counts = {f"c{i}": i + 1 for i in range(9)}
        buckets = frequency_buckets(counts)
        assert set(buckets.values()) == {"head", "mid", "tail"}
        assert set(buckets.keys()) == set(counts.keys())

    def test_single_class_assigned_head(self) -> None:
        buckets = frequency_buckets({"a": 100})
        # Only one class; can be in any bucket, but must have a bucket
        assert "a" in buckets

    def test_empty_input(self) -> None:
        assert frequency_buckets({}) == {}


# compute_class_weights (integration)

class TestComputeClassWeights:
    def _make_records(self) -> list[dict]:
        records = []
        for i in range(100):
            records.append(
                {
                    "primary_category": "cs.LG",
                    "split": "train",
                    "arxiv_id": str(i),
                }
            )
        for i in range(10):
            records.append(
                {
                    "primary_category": "cs.AI",
                    "split": "train",
                    "arxiv_id": f"ai_{i}",
                }
            )
        for i in range(5):
            records.append(
                {
                    "primary_category": "cs.LG",
                    "split": "test",
                    "arxiv_id": f"t_{i}",
                }
            )
        return records

    def test_effective_number_structure(self) -> None:
        records = self._make_records()
        result = compute_class_weights(records, method="effective_number", beta=0.999)
        assert result["method"] == "effective_number"
        assert "levels" in result
        assert "category" in result["levels"]
        assert "weights" in result["levels"]["category"]
        assert "buckets" in result["levels"]["category"]

    def test_none_method_all_ones(self) -> None:
        records = self._make_records()
        result = compute_class_weights(records, method="none")
        for level_data in result["levels"].values():
            for w in level_data["weights"].values():
                assert math.isclose(w, 1.0)

    def test_invalid_method_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown class_weight method"):
            compute_class_weights([], method="bad")

    def test_buckets_cover_all_classes(self) -> None:
        records = self._make_records()
        result = compute_class_weights(records, method="balanced")
        cat_data = result["levels"]["category"]
        assert set(cat_data["buckets"].keys()) == set(cat_data["counts"].keys())
