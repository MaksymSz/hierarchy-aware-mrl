"""Tests for data/cleaning.py — one positive and one negative case per rule."""

from __future__ import annotations

from pathlib import Path

from arxiv_mrl.data.cleaning import (
    Cleaner,
    CleaningConfig,
    filter_abstract_length,
    filter_empty_title,
    filter_english,
    filter_withdrawn,
    handle_latex,
    normalize_unicode,
    replace_entities,
    unescape_html,
)

# Transformer unit tests

class TestUnescapeHtml:
    def test_positive_ampersand(self) -> None:
        assert unescape_html("a &amp; b") == "a & b"

    def test_positive_lt_gt(self) -> None:
        assert unescape_html("&lt;html&gt;") == "<html>"

    def test_negative_plain_text_unchanged(self) -> None:
        text = "no entities here"
        assert unescape_html(text) == text


class TestNormalizeUnicode:
    def test_positive_ligature(self) -> None:
        # NFKC decomposes ﬁ (ligature) → fi
        assert normalize_unicode("ﬁle") == "file"

    def test_positive_whitespace_collapse(self) -> None:
        assert normalize_unicode("hello   world\n\t!") == "hello world !"

    def test_positive_control_char_removed(self) -> None:
        # control char \x01 should be replaced
        result = normalize_unicode("hello\x01world")
        assert "\x01" not in result

    def test_negative_normal_text_unchanged(self) -> None:
        text = "hello world"
        assert normalize_unicode(text) == text


class TestHandleLatex:
    def test_placeholder_inline_math(self) -> None:
        result = handle_latex("We have $x^2 + y^2 = r^2$.", mode="placeholder")
        assert "<math>" in result
        assert "$" not in result

    def test_placeholder_display_math(self) -> None:
        result = handle_latex("See $$E = mc^2$$.", mode="placeholder")
        assert "<math>" in result

    def test_placeholder_greek_expansion(self) -> None:
        result = handle_latex(r"The value of \alpha is small.", mode="placeholder")
        assert "alpha" in result.lower()

    def test_placeholder_text_command(self) -> None:
        result = handle_latex(r"\emph{important}", mode="placeholder")
        assert "important" in result
        assert r"\emph" not in result

    def test_strip_mode(self) -> None:
        result = handle_latex(r"Value $x$ here \textbf{bold}.", mode="strip")
        assert "$" not in result
        assert r"\textbf" not in result

    def test_keep_mode_unchanged(self) -> None:
        text = r"$x^2$ and \alpha"
        assert handle_latex(text, mode="keep") == text

    def test_negative_plain_text_unchanged_placeholder(self) -> None:
        text = "no latex at all"
        result = handle_latex(text, mode="placeholder")
        assert result.strip() == text


class TestReplaceEntities:
    _cfg = {
        "url": "<url>",
        "email": "<email>",
        "arxiv_id": "<arxiv>",
        "doi": "<doi>",
        "number": "<num>",
    }

    def test_url_replaced(self) -> None:
        result = replace_entities("See https://arxiv.org for details.", self._cfg)
        assert "<url>" in result

    def test_email_replaced(self) -> None:
        result = replace_entities("Contact user@example.com.", self._cfg)
        assert "<email>" in result

    def test_doi_replaced(self) -> None:
        result = replace_entities("doi:10.1145/1234567.1234567", self._cfg)
        assert "<doi>" in result

    def test_number_replaced_when_enabled(self) -> None:
        result = replace_entities("There are 42 examples.", self._cfg, replace_numbers=True)
        assert "<num>" in result

    def test_number_not_replaced_by_default(self) -> None:
        result = replace_entities("There are 42 examples.", self._cfg, replace_numbers=False)
        assert "42" in result

    def test_negative_plain_text_unchanged(self) -> None:
        text = "no urls or emails here"
        result = replace_entities(text, self._cfg)
        assert result == text


# Filter unit tests

class TestFilterEmptyTitle:
    def test_positive_normal_title(self) -> None:
        keep, _ = filter_empty_title({"title": "Deep Learning"})
        assert keep is True

    def test_negative_empty_title(self) -> None:
        keep, reason = filter_empty_title({"title": ""})
        assert keep is False
        assert reason == "empty_title"

    def test_negative_whitespace_title(self) -> None:
        keep, reason = filter_empty_title({"title": "   "})
        assert keep is False
        assert reason == "empty_title"

    def test_negative_missing_title(self) -> None:
        keep, reason = filter_empty_title({})
        assert keep is False


class TestFilterWithdrawn:
    def test_positive_normal_abstract(self) -> None:
        keep, _ = filter_withdrawn({"abstract": "We propose a new method for NLP."})
        assert keep is True

    def test_negative_withdrawn_paper(self) -> None:
        keep, reason = filter_withdrawn(
            {"abstract": "This paper has been withdrawn by the authors."}
        )
        assert keep is False
        assert reason == "withdrawn"

    def test_negative_withdrawn_submission(self) -> None:
        keep, reason = filter_withdrawn({"abstract": "This submission has been withdrawn."})
        assert keep is False

    def test_case_insensitive(self) -> None:
        keep, _ = filter_withdrawn({"abstract": "PAPER WITHDRAWN due to errors."})
        assert keep is False


class TestFilterAbstractLength:
    def test_positive_normal_length(self) -> None:
        abstract = " ".join(["word"] * 50)
        keep, _ = filter_abstract_length({"abstract": abstract}, min_tokens=20, max_tokens=600)
        assert keep is True

    def test_negative_too_short(self) -> None:
        abstract = " ".join(["word"] * 5)
        keep, reason = filter_abstract_length({"abstract": abstract}, min_tokens=20, max_tokens=600)
        assert keep is False
        assert reason == "abstract_too_short"

    def test_negative_too_long(self) -> None:
        abstract = " ".join(["word"] * 700)
        keep, reason = filter_abstract_length({"abstract": abstract}, min_tokens=20, max_tokens=600)
        assert keep is False
        assert reason == "abstract_too_long"


class TestFilterEnglish:
    def test_positive_english_text(self) -> None:
        abstract = (
            "We present a new method for image classification. "
            "The model is trained on a large dataset."
        )
        keep, _ = filter_english({"abstract": abstract}, threshold=0.10)
        assert keep is True

    def test_negative_non_english(self) -> None:
        # All uncommon tokens, no stopwords
        abstract = "Zxq vwp brt kfj mnd plq rtx vbn ghr fds lkj poi"
        keep, reason = filter_english({"abstract": abstract}, threshold=0.15)
        assert keep is False
        assert reason == "non_english"

    def test_negative_empty_abstract(self) -> None:
        keep, reason = filter_english({"abstract": ""}, threshold=0.15)
        assert keep is False


# Cleaner integration test


class TestCleaner:
    def _make_record(self, title: str = "Test Paper", abstract: str | None = None) -> dict:
        if abstract is None:
            abstract = "We propose a new method. " * 5
        return {"title": title, "abstract": abstract, "arxiv_id": "1234.5678"}

    def test_funnel_adds_up(self) -> None:
        """n_in = n_out + total_removed."""
        records = [self._make_record() for _ in range(10)]
        # Add a withdrawn record
        records.append(
            {
                "title": "Withdrawn",
                "abstract": "This paper has been withdrawn by the authors.",
                "arxiv_id": "9999.0000",
            }
        )
        cfg = CleaningConfig(drop_withdrawn=True, english_only=False)
        cleaner = Cleaner(cfg)
        out = cleaner.run(records)
        report = cleaner.report()
        assert report["n_in"] == len(records)
        assert report["n_out"] == len(out)
        assert report["n_in"] == report["n_out"] + report["total_removed"]

    def test_report_has_all_steps(self) -> None:
        cfg = CleaningConfig()
        cleaner = Cleaner(cfg)
        cleaner.run([self._make_record()])
        report = cleaner.report()
        assert "steps" in report
        assert len(report["steps"]) > 0

    def test_save_report(self, tmp_path: Path) -> None:
        cfg = CleaningConfig()
        cleaner = Cleaner(cfg)
        cleaner.run([self._make_record()])
        report_path = tmp_path / "cleaning_report.json"
        cleaner.save_report(report_path)
        assert report_path.exists()

    def test_withdrawn_removed(self) -> None:
        records = [
            self._make_record(abstract="This paper has been withdrawn by the authors."),
            self._make_record(abstract="We present a new neural network model. " * 5),
        ]
        cfg = CleaningConfig(drop_withdrawn=True, english_only=False)
        cleaner = Cleaner(cfg)
        out = cleaner.run(records)
        assert len(out) == 1

    def test_latex_handled(self) -> None:
        records = [self._make_record(abstract="The function $f(x) = x^2$ is quadratic. " * 5)]
        cfg = CleaningConfig(latex="placeholder", english_only=False)
        cleaner = Cleaner(cfg)
        out = cleaner.run(records)
        assert len(out) == 1
        assert "<math>" in out[0]["abstract"]
