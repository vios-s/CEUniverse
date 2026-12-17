# MIT License — Copyright (c) 2026 CEUniverse authors
"""Tests for manifest hashing, git info, and version capture."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from ceu.manifest import commit_out_dir, git_info, prepare_out_dir, sha256_file, sha256_json, versions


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

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "f.txt").write_text("a")
    for cmd in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", "commit", "-qm", "x"],
    ):
        subprocess.run(["git", "-C", str(repo), *cmd], check=True)
    clean = git_info(repo)
    assert len(clean["sha"]) == 40
    assert clean["dirty"] is False and clean["dirty_diff_sha256"] is None

    (repo / "f.txt").write_text("b")
    dirty = git_info(repo)
    assert dirty["dirty"] is True and dirty["dirty_diff_sha256"] is not None

    # A package installed inside someone else's repo must not report their commit.
    nested = repo / "venv" / "lib"
    nested.mkdir(parents=True)
    assert git_info(nested)["sha"] is None


def test_out_dir_never_deletes_existing_files(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    work = prepare_out_dir(out)  # an empty existing dir is fine
    keep = out / "keep.txt"
    keep.write_text("precious")  # appears while the run is in flight
    with pytest.raises(OSError):
        commit_out_dir(work, out)
    with pytest.raises(FileExistsError):
        prepare_out_dir(out)
    assert keep.read_text() == "precious"
    keep.unlink()
    commit_out_dir(work, out)
    assert out.is_dir() and not work.exists()


def test_versions_keys_present() -> None:
    v = versions()
    for key in ("python", "torch", "diffusers", "transformers", "peft", "accelerate", "huggingface_hub", "safetensors"):
        assert key in v
        assert v[key] is not None
