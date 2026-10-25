"""Tests for data/fingerprint.py."""

from __future__ import annotations

from pathlib import Path

from arxiv_mrl.data.fingerprint import (
    artifact_exists,
    fingerprint,
    get_git_sha,
    read_meta,
    write_meta,
)

# fingerprint()


def test_fingerprint_same_inputs_same_result(tmp_path: Path) -> None:
    """Identical inputs → identical fingerprint."""
    f = tmp_path / "data.txt"
    f.write_text("hello world", encoding="utf-8")
    fp1 = fingerprint([f], {"key": "value"})
    fp2 = fingerprint([f], {"key": "value"})
    assert fp1 == fp2


def test_fingerprint_different_content_different_result(tmp_path: Path) -> None:
    """Changed file content → different fingerprint."""
    f = tmp_path / "data.txt"
    f.write_text("version 1", encoding="utf-8")
    fp1 = fingerprint([f], {})
    f.write_text("version 2", encoding="utf-8")
    fp2 = fingerprint([f], {})
    assert fp1 != fp2


def test_fingerprint_different_config_different_result(tmp_path: Path) -> None:
    """Changed config → different fingerprint."""
    f = tmp_path / "data.txt"
    f.write_text("same content", encoding="utf-8")
    fp1 = fingerprint([f], {"param": 1})
    fp2 = fingerprint([f], {"param": 2})
    assert fp1 != fp2


def test_fingerprint_missing_file_sentinel(tmp_path: Path) -> None:
    """Non-existent file contributes a sentinel (does not crash)."""
    missing = tmp_path / "nonexistent.txt"
    fp = fingerprint([missing], {})
    assert isinstance(fp, str) and len(fp) == 16


def test_fingerprint_length(tmp_path: Path) -> None:
    f = tmp_path / "x.txt"
    f.write_bytes(b"x")
    fp = fingerprint([f], {})
    assert len(fp) == 16
    assert all(c in "0123456789abcdef" for c in fp)


# artifact_exists()


def test_artifact_exists_missing_dir(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    assert artifact_exists(stage, "abc") is False


def test_artifact_exists_missing_meta(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    assert artifact_exists(stage, "abc") is False


def test_artifact_exists_wrong_fingerprint(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    write_meta(stage, "abc123")
    assert artifact_exists(stage, "different") is False


def test_artifact_exists_matching_fingerprint(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    write_meta(stage, "abc123")
    assert artifact_exists(stage, "abc123") is True


# write_meta() / read_meta()


def test_write_read_meta_round_trip(tmp_path: Path) -> None:
    stage = tmp_path / "mystage"
    write_meta(stage, "fp42", extra={"rows": 100, "split": "train"})
    meta = read_meta(stage)
    assert meta["fingerprint"] == "fp42"
    assert meta["rows"] == 100
    assert "created_at" in meta


def test_read_meta_missing_dir(tmp_path: Path) -> None:
    meta = read_meta(tmp_path / "no_such_stage")
    assert meta == {}


def test_write_meta_creates_dir(tmp_path: Path) -> None:
    stage = tmp_path / "nested" / "stage"
    assert not stage.exists()
    write_meta(stage, "fp_test")
    assert (stage / "meta.json").exists()


# Cache invalidation integration


def test_cache_invalidation_on_content_change(tmp_path: Path) -> None:
    """Changing the input file should make artifact_exists() return False."""
    raw = tmp_path / "manifest.jsonl"
    raw.write_text('{"arxiv_id": "1234.5678"}\n', encoding="utf-8")

    fp_v1 = fingerprint([raw], {})
    stage = tmp_path / "dedup"
    write_meta(stage, fp_v1)
    assert artifact_exists(stage, fp_v1)

    raw.write_text('{"arxiv_id": "9999.0000"}\n', encoding="utf-8")
    fp_v2 = fingerprint([raw], {})

    assert fp_v1 != fp_v2
    assert not artifact_exists(stage, fp_v2)


def test_cache_hit_identical_inputs(tmp_path: Path) -> None:
    """Same content → fingerprint matches → cache hit."""
    raw = tmp_path / "manifest.jsonl"
    raw.write_text('{"arxiv_id": "1234.5678"}\n', encoding="utf-8")

    fp = fingerprint([raw], {})
    stage = tmp_path / "dedup"
    write_meta(stage, fp)

    # Read same file again
    fp2 = fingerprint([raw], {})
    assert fp == fp2
    assert artifact_exists(stage, fp2)


# get_git_sha()


def test_get_git_sha_returns_string_or_none() -> None:
    """get_git_sha should return a non-empty hex string or None."""
    root = Path(__file__).resolve().parents[1]
    sha = get_git_sha(root)
    if sha is not None:
        assert len(sha) == 40
        assert all(c in "0123456789abcdef" for c in sha)
