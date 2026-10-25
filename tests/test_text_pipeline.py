"""Tests for data/text_pipeline.py — per-step tests and stateful-step train-only check."""

from __future__ import annotations

from arxiv_mrl.data.text_pipeline import (
    ExpandAbbreviationsStep,
    LowercaseStep,
    RemovePunctStep,
    RemoveStopwordsStep,
    StemSnowballStep,
    TextPipeline,
)

# Stateless step unit tests

class TestLowercaseStep:
    def test_lowercases_tokens(self) -> None:
        step = LowercaseStep()
        assert step.transform(["Hello", "WORLD"]) == ["hello", "world"]

    def test_empty_list(self) -> None:
        step = LowercaseStep()
        assert step.transform([]) == []


class TestRemovePunctStep:
    def test_removes_pure_punct(self) -> None:
        step = RemovePunctStep()
        result = step.transform(["hello", ".", ",", "world", "!"])
        assert "hello" in result
        assert "world" in result
        # Pure punctuation tokens removed
        assert "." not in result
        assert "," not in result

    def test_keeps_placeholders(self) -> None:
        step = RemovePunctStep()
        result = step.transform(["<math>", "<url>", ","])
        assert "<math>" in result
        assert "<url>" in result

    def test_keeps_alphanumeric(self) -> None:
        step = RemovePunctStep()
        result = step.transform(["model3", "v2"])
        assert "model3" in result
        assert "v2" in result


class TestExpandAbbreviationsStep:
    def test_expansion(self) -> None:
        step = ExpandAbbreviationsStep({"w.r.t.": "with respect to"})
        result = step.transform(["result", "w.r.t.", "baseline"])
        assert "with" in result
        assert "respect" in result
        assert "to" in result
        assert "w.r.t." not in result

    def test_unknown_token_unchanged(self) -> None:
        step = ExpandAbbreviationsStep({"e.g.": "for example"})
        result = step.transform(["hello"])
        assert result == ["hello"]


class TestStemSnowballStep:
    def test_stems_english(self) -> None:
        step = StemSnowballStep()
        result = step.transform(["running", "models", "classification"])
        orig_tokens = ["running", "models", "classification"]
        assert all(len(t) <= len(orig) for t, orig in zip(result, orig_tokens, strict=False))

    def test_empty_list(self) -> None:
        step = StemSnowballStep()
        assert step.transform([]) == []


# Stateful step tests

class TestRemoveStopwordsStep:
    def test_removes_common_stopwords(self) -> None:
        step = RemoveStopwordsStep(base="nltk_english", extra=["paper"], domain_df_threshold=1.0)
        step.fit(
            [
                ["we", "propose", "paper", "method"],
                ["we", "show", "paper", "result"],
            ]
        )
        result = step.transform(["we", "propose", "paper", "method"])
        # "paper" is in extra stopwords
        assert "paper" not in result
        # "method" only in 1/2 train docs (50% < 100%) → NOT a domain stopword
        assert "method" in result

    def test_domain_stopwords_fitted_on_train_only(self) -> None:
        """A token that appears only in test must NOT be in domain stop words."""
        step = RemoveStopwordsStep(
            base="nltk_english",
            extra=[],
            domain_df_threshold=0.10,
        )
        train_tokens = [["the", "model", "achieves"] for _ in range(10)]
        step.fit(train_tokens)
        # A token that only appears in test (not fitted)
        test_only_token = "xyzunseentoken123"
        result = step.transform([test_only_token])
        # The test-only token should NOT have been removed as a domain stopword
        assert test_only_token in result

    def test_domain_stopwords_high_df_removed(self) -> None:
        """Tokens in > threshold fraction of train docs become domain stop words."""
        step = RemoveStopwordsStep(base="nltk_english", extra=[], domain_df_threshold=0.30)
        # "neural" appears in all 10 training docs (df=1.0 > 0.30)
        train_tokens = [["neural", "network", f"paper{i}"] for i in range(10)]
        step.fit(train_tokens)
        result = step.transform(["neural", "network"])
        # "neural" should be filtered as domain stopword
        assert "neural" not in result


class TestTextPipeline:
    _CONFIG = {
        "views": {
            "raw": [],
            "neural": ["lowercase"],
            "sparse": ["lowercase", "remove_punct", "remove_stopwords"],
        },
        "stopwords": {
            "base": "nltk_english",
            "extra": [],
            "domain_df_threshold": 0.30,
        },
    }

    def test_transform_one_returns_all_views(self) -> None:
        pipeline = TextPipeline(self._CONFIG)
        tokens = ["We", "propose", "a", "new", "method"]
        pipeline.fit([tokens])
        result = pipeline.transform_one(tokens)
        assert set(result.keys()) == {"raw", "neural", "sparse"}

    def test_raw_view_unchanged(self) -> None:
        pipeline = TextPipeline(self._CONFIG)
        tokens = ["Hello", "World"]
        pipeline.fit([tokens])
        result = pipeline.transform_one(tokens)
        assert result["raw"] == tokens

    def test_neural_view_lowercased(self) -> None:
        pipeline = TextPipeline(self._CONFIG)
        tokens = ["Hello", "World"]
        pipeline.fit([tokens])
        result = pipeline.transform_one(tokens)
        assert result["neural"] == ["hello", "world"]

    def test_stateful_step_fitted_on_train_only(self) -> None:
        """A token that appears only in test (not in fit data) must not be
        removed as a domain stop word."""
        pipeline = TextPipeline(
            {
                "views": {"sparse": ["lowercase", "remove_stopwords"]},
                "stopwords": {"base": "nltk_english", "extra": [], "domain_df_threshold": 0.10},
            }
        )
        train_tokens = [["the", "model", f"word{i}"] for i in range(20)]
        pipeline.fit(train_tokens)
        test_only = ["xyzuniquetest999"]
        result = pipeline.transform_one(test_only)
        assert "xyzuniquetest999" in result["sparse"]

    def test_views_report_structure(self) -> None:
        pipeline = TextPipeline(self._CONFIG)
        train = [["we", "propose", "new", "method"] for _ in range(5)]
        pipeline.fit(train)
        report = pipeline.views_report(train, vocab=set(["we", "propose", "new", "method"]))
        for view_name in ("raw", "neural", "sparse"):
            assert view_name in report
            assert "vocab_size" in report[view_name]
            assert "mean_length" in report[view_name]
            assert "oov_rate" in report[view_name]
