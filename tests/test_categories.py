"""Tests for data/categories.py — aliases, legacy, rare-class policy, unseen."""

from __future__ import annotations

from collections import Counter

from arxiv_mrl.data.categories import (
    ALIAS_MAP,
    LEGACY_MAP,
    CategoryNormalizer,
    _parent,
    apply_rare_class_policy,
    is_bare_archive,
    normalize_category,
    normalize_record_categories,
    report_unseen_categories,
    synthetic_other_categories,
)

# Dummy counts and taxonomy set
_TAXONOMY = {"cs.LG", "cs.AI", "cs.IT", "math.NA", "stat.TH", "eess.SY", "econ.GN", "math.AG"}


# normalize_category

class TestNormalizeCategory:
    def test_alias_math_it_to_cs_it(self) -> None:
        assert normalize_category("math.IT", ALIAS_MAP, LEGACY_MAP) == "cs.IT"

    def test_alias_stat_th_to_math_st(self) -> None:
        assert normalize_category("stat.TH", ALIAS_MAP, LEGACY_MAP) == "math.ST"

    def test_legacy_alg_geom_to_math_ag(self) -> None:
        assert normalize_category("alg-geom", ALIAS_MAP, LEGACY_MAP) == "math.AG"

    def test_legacy_cmp_lg_to_cs_cl(self) -> None:
        assert normalize_category("cmp-lg", ALIAS_MAP, LEGACY_MAP) == "cs.CL"

    def test_legacy_chao_dyn_to_nlin_cd(self) -> None:
        assert normalize_category("chao-dyn", ALIAS_MAP, LEGACY_MAP) == "nlin.CD"

    def test_unknown_code_unchanged(self) -> None:
        assert normalize_category("cs.LG", ALIAS_MAP, LEGACY_MAP) == "cs.LG"

    def test_empty_string(self) -> None:
        assert normalize_category("", ALIAS_MAP, LEGACY_MAP) == ""


# normalize_record_categories

class TestNormalizeRecordCategories:
    def test_primary_normalized(self) -> None:
        record = {"primary_category": "math.IT", "categories": ("math.IT", "cs.LG")}
        result = normalize_record_categories(record, ALIAS_MAP, LEGACY_MAP)
        assert result["primary_category"] == "cs.IT"

    def test_cross_list_deduplicated(self) -> None:
        record = {"primary_category": "math.IT", "categories": ("math.IT", "cs.IT", "cs.LG")}
        result = normalize_record_categories(record, ALIAS_MAP, LEGACY_MAP)
        assert result["categories"].count("cs.IT") == 1

    def test_secondary_categories_set_correctly(self) -> None:
        record = {"primary_category": "cs.LG", "categories": ("cs.LG", "cs.AI")}
        result = normalize_record_categories(record, ALIAS_MAP, LEGACY_MAP)
        assert "cs.AI" in result["secondary_categories"]
        assert "cs.LG" not in result["secondary_categories"]


# is_bare_archive

class TestIsBareArchive:
    def test_astro_ph_is_bare(self) -> None:
        assert is_bare_archive("astro-ph") is True

    def test_cond_mat_is_bare(self) -> None:
        assert is_bare_archive("cond-mat") is True

    def test_cs_lg_is_not_bare(self) -> None:
        assert is_bare_archive("cs.LG") is False

    def test_hep_th_is_bare(self) -> None:
        assert is_bare_archive("hep-th") is True


# _parent

class TestParent:
    def test_dotted(self) -> None:
        assert _parent("cs.LG") == "cs"

    def test_already_at_top(self) -> None:
        assert _parent("cs") == "cs"

    def test_astro_ph_subcategory(self) -> None:
        assert _parent("astro-ph.GA") == "astro-ph"


# synthetic_other_categories

class TestSyntheticOtherCategories:
    def test_dotted_categories_produce_other_bucket(self) -> None:
        result = synthetic_other_categories({"cs.LG", "cs.AI", "astro-ph.GA"})
        assert result == {"cs.other", "astro-ph.other"}

    def test_bare_archive_has_no_bucket(self) -> None:
        assert synthetic_other_categories({"math-ph"}) == set()

    def test_matches_what_merge_to_parent_can_produce(self) -> None:
        """Processed-stage taxonomy checks must accept every bucket
        merge_to_parent can emit, or legitimately remapped records are
        wrongly flagged as unknown categories."""
        train_counts = Counter({"cs.LG": 1})  # below min_support -> rare
        updated, remap = apply_rare_class_policy(
            [{"primary_category": "cs.LG", "split": "train"}],
            train_counts,
            min_support=50,
            policy="merge_to_parent",
            taxonomy_categories={"cs.LG"},
        )
        produced = {r["primary_category"] for r in updated}
        assert produced <= synthetic_other_categories({"cs.LG"})
        assert remap == {"cs.LG": "cs.other"}


# apply_rare_class_policy

class TestApplyRareClassPolicy:
    def _make_records(self) -> list[dict]:
        records = []
        for i in range(60):
            records.append({"primary_category": "cs.LG", "split": "train", "arxiv_id": str(i)})
        for i in range(3):
            records.append({"primary_category": "cs.AI", "split": "train", "arxiv_id": f"ai_{i}"})
        for i in range(5):
            records.append({"primary_category": "cs.LG", "split": "test", "arxiv_id": f"t_{i}"})
        return records

    def test_merge_to_parent(self) -> None:
        from collections import Counter

        records = self._make_records()
        counts: Counter[str] = Counter(
            r["primary_category"] for r in records if r["split"] == "train"
        )
        updated, remap = apply_rare_class_policy(
            records,
            counts,
            min_support=10,
            policy="merge_to_parent",
            taxonomy_categories=_TAXONOMY,
        )
        # cs.AI (3 < 10) should be remapped to cs.other
        assert "cs.AI" in remap
        assert remap["cs.AI"] == "cs.other"
        # cs.LG (60 >= 10) should not be remapped
        assert "cs.LG" not in remap

    def test_drop_policy(self) -> None:
        from collections import Counter

        records = self._make_records()
        counts: Counter[str] = Counter(
            r["primary_category"] for r in records if r["split"] == "train"
        )
        updated, remap = apply_rare_class_policy(
            records,
            counts,
            min_support=10,
            policy="drop",
            taxonomy_categories=_TAXONOMY,
        )
        cats = {r["primary_category"] for r in updated}
        assert "cs.AI" not in cats

    def test_keep_policy(self) -> None:
        from collections import Counter

        records = self._make_records()
        counts: Counter[str] = Counter(
            r["primary_category"] for r in records if r["split"] == "train"
        )
        updated, remap = apply_rare_class_policy(
            records,
            counts,
            min_support=10,
            policy="keep",
            taxonomy_categories=_TAXONOMY,
        )
        assert len(remap) == 0
        assert len(updated) == len(records)


# report_unseen_categories

class TestReportUnseenCategories:
    def test_unseen_reported_for_val(self) -> None:
        records = [
            {"primary_category": "cs.LG", "split": "train"},
            {"primary_category": "cs.AI", "split": "train"},
            {"primary_category": "cs.RO", "split": "val"},
            {"primary_category": "cs.LG", "split": "val"},
        ]
        train_labels = {"cs.LG", "cs.AI"}
        report = report_unseen_categories(records, train_labels)
        assert "val" in report
        assert report["val"].get("cs.RO", 0) == 1

    def test_no_unseen_returns_empty(self) -> None:
        records = [
            {"primary_category": "cs.LG", "split": "train"},
            {"primary_category": "cs.LG", "split": "val"},
        ]
        report = report_unseen_categories(records, {"cs.LG"})
        assert "val" not in report or report.get("val", {}) == {}


# CategoryNormalizer integration

class TestCategoryNormalizer:
    def _make_records(self) -> list[dict]:
        records = []
        for i in range(60):
            records.append(
                {
                    "arxiv_id": str(i),
                    "primary_category": "cs.LG",
                    "categories": ("cs.LG",),
                    "split": "train",
                }
            )
        for i in range(3):
            records.append(
                {
                    "arxiv_id": f"legacy_{i}",
                    "primary_category": "alg-geom",
                    "categories": ("alg-geom",),
                    "split": "train",
                }
            )
        for i in range(5):
            records.append(
                {
                    "arxiv_id": f"test_{i}",
                    "primary_category": "cs.LG",
                    "categories": ("cs.LG",),
                    "split": "test",
                }
            )
        return records

    def test_legacy_normalized(self) -> None:
        normalizer = CategoryNormalizer(min_support_train=50, rare_policy="merge_to_parent")
        records = self._make_records()
        out = normalizer.run(records)
        cats = {r["primary_category"] for r in out}
        assert "alg-geom" not in cats

    def test_label_report_structure(self) -> None:
        normalizer = CategoryNormalizer(min_support_train=10, rare_policy="keep")
        records = self._make_records()
        out = normalizer.run(records)
        report = normalizer.label_report(out)
        assert "counts_after_normalization" in report
        assert "remap" in report
