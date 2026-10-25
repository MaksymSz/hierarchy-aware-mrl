"""Tests for data/validation.py — one test per check with deliberately broken frames."""

from __future__ import annotations

from arxiv_mrl.data.validation import (
    check_categories_in_taxonomy,
    check_cleaning_funnel_ratio,
    check_dates_in_window,
    check_min_classes_per_split,
    check_split_ratios,
    check_text_hash_leakage,
    check_unique_ids,
    validate_processed,
)

# Helper factories

def _make_record(
    arxiv_id: str = "1234.5678",
    title: str = "Test",
    abstract: str = "An abstract.",
    submitted_at: str = "2021-01-01",
    primary_category: str = "cs.LG",
    split: str = "train",
) -> dict:
    return {
        "arxiv_id": arxiv_id,
        "title": title,
        "abstract": abstract,
        "submitted_at": submitted_at,
        "primary_category": primary_category,
        "split": split,
    }


# check_unique_ids

class TestCheckUniqueIds:
    def test_no_leakage_passes(self) -> None:
        records = [
            _make_record("1.1", split="train"),
            _make_record("2.1", split="val"),
        ]
        assert check_unique_ids(records) == []

    def test_same_id_in_two_splits_fails(self) -> None:
        records = [
            _make_record("1234.5678", split="train"),
            _make_record("1234.5678", split="test"),
        ]
        errors = check_unique_ids(records)
        assert len(errors) > 0
        assert "1234.5678" in errors[0]


# check_text_hash_leakage

class TestCheckTextHashLeakage:
    def test_no_leakage_passes(self) -> None:
        records = [
            _make_record("a", title="Title A", abstract="Abstract A", split="train"),
            _make_record("b", title="Title B", abstract="Abstract B", split="val"),
        ]
        assert check_text_hash_leakage(records) == []

    def test_duplicate_text_in_two_splits_fails(self) -> None:
        records = [
            _make_record("a", title="Same Title", abstract="Same Abstract", split="train"),
            _make_record("b", title="Same Title", abstract="Same Abstract", split="test"),
        ]
        errors = check_text_hash_leakage(records)
        assert len(errors) > 0


# check_split_ratios


class TestCheckSplitRatios:
    def _make_split_records(self, n_train: int, n_val: int, n_test: int) -> list[dict]:
        records = []
        for i in range(n_train):
            records.append(_make_record(f"tr{i}", split="train"))
        for i in range(n_val):
            records.append(_make_record(f"va{i}", split="val"))
        for i in range(n_test):
            records.append(_make_record(f"te{i}", split="test"))
        return records

    def test_correct_ratios_pass(self) -> None:
        records = self._make_split_records(80, 10, 10)
        errors = check_split_ratios(records, expected_ratios=(0.8, 0.1, 0.1))
        assert errors == []

    def test_wrong_ratio_fails(self) -> None:
        # 50/25/25 instead of 80/10/10
        records = self._make_split_records(50, 25, 25)
        errors = check_split_ratios(records, expected_ratios=(0.8, 0.1, 0.1), tolerance=0.02)
        assert len(errors) > 0


# check_min_classes_per_split

class TestCheckMinClassesPerSplit:
    def test_sufficient_classes_pass(self) -> None:
        records = [
            _make_record("a", primary_category="cs.LG", split="train"),
            _make_record("b", primary_category="cs.AI", split="train"),
            _make_record("c", primary_category="cs.LG", split="val"),
            _make_record("d", primary_category="cs.AI", split="val"),
        ]
        assert check_min_classes_per_split(records, min_classes=2) == []

    def test_single_class_in_val_fails(self) -> None:
        records = [
            _make_record("a", primary_category="cs.LG", split="train"),
            _make_record("b", primary_category="cs.AI", split="train"),
            _make_record("c", primary_category="cs.LG", split="val"),  # only one class
        ]
        errors = check_min_classes_per_split(records, min_classes=2)
        assert len(errors) > 0
        assert "val" in errors[0]


# check_dates_in_window


class TestCheckDatesInWindow:
    def test_in_window_passes(self) -> None:
        records = [_make_record(submitted_at="2021-06-01")]
        errors = check_dates_in_window(records, "2020-01-01", "2022-12-31")
        assert errors == []

    def test_before_window_fails(self) -> None:
        records = [_make_record(submitted_at="2018-01-01")]
        errors = check_dates_in_window(records, "2020-01-01", "2022-12-31")
        assert len(errors) > 0

    def test_after_window_fails(self) -> None:
        records = [_make_record(submitted_at="2025-01-01")]
        errors = check_dates_in_window(records, "2020-01-01", "2022-12-31")
        assert len(errors) > 0

    def test_no_window_skips(self) -> None:
        records = [_make_record(submitted_at="1990-01-01")]
        assert check_dates_in_window(records, None, None) == []


# check_categories_in_taxonomy

class TestCheckCategoriesInTaxonomy:
    def test_known_category_passes(self) -> None:
        records = [_make_record(primary_category="cs.LG")]
        errors = check_categories_in_taxonomy(records, {"cs.LG", "cs.AI"})
        assert errors == []

    def test_unknown_category_reported(self) -> None:
        records = [_make_record(primary_category="xx.ZZ")]
        errors = check_categories_in_taxonomy(records, {"cs.LG"})
        assert len(errors) > 0
        assert "xx.ZZ" in errors[0]


# check_cleaning_funnel_ratio


class TestCheckCleaningFunnelRatio:
    def test_low_removal_rate_passes(self) -> None:
        report = {"removal_rate": 0.05}
        assert check_cleaning_funnel_ratio(report, max_removal_rate=0.30) == []

    def test_high_removal_rate_fails(self) -> None:
        report = {"removal_rate": 0.50}
        errors = check_cleaning_funnel_ratio(report, max_removal_rate=0.30)
        assert len(errors) > 0


# validate_processed integration

class TestValidateProcessed:
    def _clean_records(self) -> list[dict]:
        records = []
        for i in range(80):
            records.append(
                _make_record(
                    f"tr{i}",
                    title=f"Train paper {i}",
                    abstract=f"A unique abstract for train paper number {i}.",
                    primary_category="cs.LG" if i % 2 == 0 else "cs.AI",
                    split="train",
                    submitted_at="2021-01-01",
                )
            )
        for i in range(10):
            records.append(
                _make_record(
                    f"va{i}",
                    title=f"Val paper {i}",
                    abstract=f"A unique abstract for val paper number {i}.",
                    primary_category="cs.LG" if i % 2 == 0 else "cs.AI",
                    split="val",
                    submitted_at="2021-06-01",
                )
            )
        for i in range(10):
            records.append(
                _make_record(
                    f"te{i}",
                    title=f"Test paper {i}",
                    abstract=f"A unique abstract for test paper number {i}.",
                    primary_category="cs.LG" if i % 2 == 0 else "cs.AI",
                    split="test",
                    submitted_at="2021-09-01",
                )
            )
        return records

    def test_clean_data_passes(self) -> None:
        errors = validate_processed(self._clean_records())
        assert errors == [], f"Unexpected errors: {errors}"

    def test_duplicate_id_detected(self) -> None:
        records = self._clean_records()
        records.append(_make_record("tr0", split="test"))
        errors = validate_processed(records)
        assert any("tr0" in e for e in errors)
