"""Tests for data/tokenization.py.

Parametrized tests cover the five tokenization rules from the plan,
including the plan's own example phrases.
"""

from __future__ import annotations

import pytest

from arxiv_mrl.data.tokenization import Tokenizer, TokenizerConfig, tokenize

# Rule 1: Space / tab / newline always delimit

@pytest.mark.parametrize(
    "text, expected_contains",
    [
        ("hello world", ["hello", "world"]),
        ("a\tb", ["a", "b"]),
        ("x\ny", ["x", "y"]),
        ("one  two  three", ["one", "two", "three"]),
    ],
)
def test_whitespace_delimits(text: str, expected_contains: list[str]) -> None:
    result = tokenize(text)
    for tok in expected_contains:
        assert tok in result


# Rule 2: Punctuation between digits stays inside the number

@pytest.mark.parametrize(
    "text, expected_token",
    [
        ("value is 3.14 exactly", "3.14"),
        ("population of 1,000 people", "1,000"),
        ("meeting at 12:30 today", "12:30"),
        ("rate 2.5e-3 measured", "2.5e-3"),
    ],
)
def test_numeric_internal_punct_preserved(text: str, expected_token: str) -> None:
    cfg = TokenizerConfig(keep_numeric_punct=True)
    result = Tokenizer(cfg).tokenize(text)
    assert expected_token in result, f"Expected {expected_token!r} in {result}"


def test_numeric_internal_punct_disabled() -> None:
    """When keep_numeric_punct=False, numeric tokens may be split."""
    cfg = TokenizerConfig(keep_numeric_punct=False)
    result = Tokenizer(cfg).tokenize("value 3.14")
    assert isinstance(result, list)


# Rule 3: Periods in known abbreviations stay

@pytest.mark.parametrize(
    "text, expected_token",
    [
        ("See e.g. this paper", "e.g."),
        ("Smith et al. proposed", "et al."),
        ("i.e. we show that", "i.e."),
        ("w.r.t. the baseline", "w.r.t."),
        ("compare cf. prior work", "cf."),
    ],
)
def test_abbreviations_preserved(text: str, expected_token: str) -> None:
    cfg = TokenizerConfig(
        abbreviations=(
            "e.g.",
            "i.e.",
            "et al.",
            "etc.",
            "fig.",
            "eq.",
            "vs.",
            "resp.",
            "cf.",
            "approx.",
            "w.r.t.",
            "i.i.d.",
            "s.t.",
            "a.k.a.",
        )
    )
    result = Tokenizer(cfg).tokenize(text)
    assert expected_token in result, f"Expected {expected_token!r} in {result}"


# Rule 4: Internal apostrophes stay

@pytest.mark.parametrize(
    "text, expected_token",
    [
        ("isn't that interesting", "isn't"),
        ("the Smiths' results", "Smiths'"),
        ("we're using this method", "we're"),
    ],
)
def test_internal_apostrophes_preserved(text: str, expected_token: str) -> None:
    cfg = TokenizerConfig(keep_internal_apostrophes=True)
    result = Tokenizer(cfg).tokenize(text)
    assert expected_token in result, f"Expected {expected_token!r} in {result}"


def test_apostrophes_split_when_disabled() -> None:
    cfg = TokenizerConfig(keep_internal_apostrophes=False)
    result = Tokenizer(cfg).tokenize("isn't")
    assert "isn" in result or "t" in result or "isn't" not in result


# Rule 5: Hyphen policy

def test_hyphens_keep_compounds() -> None:
    cfg = TokenizerConfig(hyphens="keep_compounds")
    result = Tokenizer(cfg).tokenize("state-of-the-art results")
    assert "state-of-the-art" in result


def test_hyphens_split() -> None:
    cfg = TokenizerConfig(hyphens="split")
    result = Tokenizer(cfg).tokenize("state-of-the-art")
    assert "state" in result
    assert "of" in result
    assert "state-of-the-art" not in result


def test_hyphens_split_numeric_ranges() -> None:
    cfg = TokenizerConfig(hyphens="split_numeric_ranges")
    result = Tokenizer(cfg).tokenize("between 10-20 items")
    assert "10" in result
    assert "20" in result
    assert "10-20" not in result


def test_hyphens_split_numeric_ranges_keeps_compounds() -> None:
    cfg = TokenizerConfig(hyphens="split_numeric_ranges")
    result = Tokenizer(cfg).tokenize("state-of-the-art method")
    assert "state-of-the-art" in result


# Rule 6: Placeholder tokens are atomic

@pytest.mark.parametrize(
    "placeholder",
    ["<math>", "<url>", "<email>", "<arxiv>", "<doi>", "<num>"],
)
def test_placeholders_are_atomic(placeholder: str) -> None:
    result = tokenize(f"result is {placeholder} here")
    assert placeholder in result


# Empty input

def test_empty_string_returns_empty_list() -> None:
    assert tokenize("") == []


# Invalid config

def test_invalid_hyphens_policy_raises() -> None:
    with pytest.raises(ValueError, match="Unknown hyphens policy"):
        TokenizerConfig(hyphens="bad_policy")


# Speed benchmark (marked slow, skipped in normal runs)

@pytest.mark.slow
def test_throughput_20k_abstracts_per_second() -> None:
    """Tokenizer must handle >= 20k abstracts/s on one core."""
    import time

    tok = Tokenizer(TokenizerConfig())
    abstract = (
        "We propose a new method for image classification using deep neural networks. "
        "The model achieves state-of-the-art results, e.g. 3.14% improvement over baselines. "
        "We evaluate on 1,000 images and show significant gains. "
        "$L_2$ regularisation and \\alpha decay are used."
    )
    n = 20_000
    start = time.monotonic()
    for _ in range(n):
        tok.tokenize(abstract)
    elapsed = time.monotonic() - start
    rate = n / elapsed
    assert rate >= 20_000, f"Tokenizer too slow: {rate:.0f} abstracts/s (need 20,000)"
