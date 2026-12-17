# MIT License — Copyright (c) 2026 CEUniverse authors
"""Tests for packaged YAML registry resolution, RunSpec example configs, and NC isolation."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ceu.registry import default_registry_dir, get_method_module, load_registry
from ceu.spec import RunSpec


def test_default_registry_resolves_outside_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    reg_dir = default_registry_dir()
    assert reg_dir.is_dir()
    entries = load_registry(reg_dir)
    assert len(entries) == 46


def test_packaged_manifests_match_root_methods() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    root_dir = repo_root / "methods"
    pkg_dir = repo_root / "src" / "ceu" / "data" / "methods"
    root_files = sorted(p.name for p in root_dir.glob("*.yaml") if not p.name.startswith("_"))
    pkg_files = sorted(p.name for p in pkg_dir.glob("*.yaml") if not p.name.startswith("_"))
    assert root_files == pkg_files
    for name in root_files:
        assert (pkg_dir / name).read_text(encoding="utf-8") == (root_dir / name).read_text(encoding="utf-8")


def test_example_configs_validate_against_runspec() -> None:
    cfg_dir = Path(__file__).resolve().parents[1] / "configs"
    cfgs = sorted(cfg_dir.glob("*.json"))
    assert len(cfgs) >= 6
    for p in cfgs:
        raw = json.loads(p.read_text(encoding="utf-8"))
        spec = RunSpec.model_validate(raw)
        assert spec.method
        mod = get_method_module(spec.method)
        assert hasattr(mod, "run")


def test_non_commercial_guard_blocks_nc_methods_when_env_set(monkeypatch: pytest.MonkeyPatch) -> None:
    assert os.environ.get("CEU_DISABLE_NC") is None
    mod_mit = get_method_module("uce")
    assert hasattr(mod_mit, "run")

    monkeypatch.setenv("CEU_DISABLE_NC", "1")
    # Commercial MIT/Apache methods remain allowed
    assert get_method_module("uce") is mod_mit
    # Non-commercial methods in ceu.methods_nc raise PermissionError
    for nc_id in ("mace", "ant", "trce_stage1", "trce_stage2"):
        with pytest.raises(PermissionError, match="CEU_DISABLE_NC=1"):
            get_method_module(nc_id)
    # Truly unknown methods still raise ModuleNotFoundError
    with pytest.raises(ModuleNotFoundError):
        get_method_module("does_not_exist_xyz")
