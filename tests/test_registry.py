# MIT License — Copyright (c) 2026 CEUniverse authors
"""Tests for methods/*.yaml registry loading and hashing."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from ceu.registry import load_registry, registry_sha256


def _write_entry(directory: Path, filename: str, method_id: str, extra_desc: str = "x") -> Path:
    data = {
        "id": method_id,
        "name": f"Method {method_id}",
        "paper": {"arxiv": "0000.00000", "venue": "Test", "tables_used": ["T1"]},
        "family": "closed_form",
        "mechanism": extra_desc,
        "backbones": {"sd14": "primary"},
        "accepts": {"multi_erase": True, "preserve": True, "anchor": True},
        "output_kind": "delta",
        "original": {"licence": "MIT"},
        "status": "planned",
    }
    p = directory / filename
    p.write_text(yaml.safe_dump(data))
    return p


def test_load_registry_ignores_underscore_and_hashes(tmp_path: Path) -> None:
    _write_entry(tmp_path, "_template.yaml", "_template")
    _write_entry(tmp_path, "alpha.yaml", "alpha", "desc1")
    beta = _write_entry(tmp_path, "beta.yaml", "beta", "desc2")

    reg = load_registry(tmp_path)
    assert sorted(reg) == ["alpha", "beta"]
    sha1 = registry_sha256(tmp_path)
    sha2 = registry_sha256(tmp_path)
    assert sha1 == sha2

    _write_entry(tmp_path, beta.name, "beta", "desc2-modified")
    assert registry_sha256(tmp_path) != sha1


def test_load_registry_stem_mismatch_raises(tmp_path: Path) -> None:
    _write_entry(tmp_path, "alpha.yaml", "wrong_id")
    with pytest.raises(ValueError, match="does not match file stem"):
        load_registry(tmp_path)


def test_shipped_manifests_have_no_placeholder_arxiv_ids() -> None:
    for entry in load_registry(Path(__file__).resolve().parents[1] / "methods").values():
        assert entry.paper.arxiv is None or not entry.paper.arxiv.endswith(".00000"), entry.id
