# MIT License — Copyright (c) 2026 CEUniverse authors
"""Tests for manifest hashing, git info, and version capture."""
from __future__ import annotations

from pathlib import Path

from ceu.manifest import git_info, sha256_file, sha256_json, versions


def test_sha256_json_key_order_independent() -> None:
    h1 = sha256_json({"b": [1, 2], "a": {"y": 2, "x": 1}})
    h2 = sha256_json({"a": {"x": 1, "y": 2}, "b": [1, 2]})
    assert h1 == h2


def test_sha256_file(tmp_path: Path) -> None:
    p = tmp_path / "data.bin"
    p.write_bytes(b"hello ceuniverse")
    assert len(sha256_file(p)) == 64


def test_git_info_non_git_and_repo(tmp_path: Path) -> None:
    outside = git_info(tmp_path)
    assert outside == {"sha": None, "dirty": False, "dirty_diff_sha256": None}

    repo_root = Path(__file__).resolve().parents[1]
    inside = git_info(repo_root)
    assert isinstance(inside["sha"], str) and len(inside["sha"]) == 40
    assert inside["dirty"] is True
    assert inside["dirty_diff_sha256"] is not None


def test_versions_keys_present() -> None:
    v = versions()
    for key in ("python", "torch", "diffusers", "transformers", "peft", "accelerate", "huggingface_hub", "safetensors"):
        assert key in v
        assert v[key] is not None
