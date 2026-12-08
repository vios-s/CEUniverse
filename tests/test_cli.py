# MIT License — Copyright (c) 2026 CEUniverse authors
"""Tests for the `ceu` CLI entrypoints."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml


def test_cli_env() -> None:
    res = subprocess.run([sys.executable, "-m", "ceu.cli", "env"], capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    assert "torch" in data and "diffusers" in data


def test_cli_registry_validate(tmp_path: Path) -> None:
    entry = {
        "id": "demo",
        "name": "Demo",
        "paper": {"arxiv": "0000.00000", "venue": "Test", "tables_used": []},
        "family": "closed_form",
        "mechanism": "test",
        "backbones": {"sd14": "primary"},
        "accepts": {"multi_erase": True, "preserve": False, "anchor": True},
        "output_kind": "delta",
        "original": {"licence": "MIT"},
        "status": "planned",
    }
    (tmp_path / "demo.yaml").write_text(yaml.safe_dump(entry))
    res = subprocess.run(
        [sys.executable, "-m", "ceu.cli", "registry", "validate", "--dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(res.stdout)
    assert out["valid"] is True and out["count"] == 1


def test_cli_make_tiny(tmp_path: Path) -> None:
    dest = tmp_path / "tiny_cli"
    subprocess.run(
        [sys.executable, "-m", "ceu.cli", "make-tiny", str(dest)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (dest / "model_index.json").is_file()
