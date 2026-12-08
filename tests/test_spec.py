# MIT License — Copyright (c) 2026 CEUniverse authors
"""Tests for pydantic RunSpec, MethodEntry, and Done schemas."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from ceu.spec import BackboneRef, Done, MethodEntry, OutputFileInfo, RunSpec, load_run_spec


def _base_spec_dict(tmp_path: Path) -> dict:
    return {
        "method": "uce",
        "backbone": {"id": "sd14", "path": str(tmp_path / "model")},
        "erase": ["Andy Warhol"],
        "out_dir": str(tmp_path / "out"),
    }


def test_run_spec_rejects_extra_key(tmp_path: Path) -> None:
    d = _base_spec_dict(tmp_path)
    d["unexpected"] = 123
    with pytest.raises(ValidationError):
        RunSpec.model_validate(d)


def test_run_spec_rejects_empty_or_blank_erase(tmp_path: Path) -> None:
    d = _base_spec_dict(tmp_path)
    d["erase"] = []
    with pytest.raises(ValidationError):
        RunSpec.model_validate(d)

    d["erase"] = ["   "]
    with pytest.raises(ValidationError):
        RunSpec.model_validate(d)


def test_run_spec_rejects_bad_device(tmp_path: Path) -> None:
    d = _base_spec_dict(tmp_path)
    d["device"] = "tpu"
    with pytest.raises(ValidationError):
        RunSpec.model_validate(d)


def test_load_run_spec_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(_base_spec_dict(tmp_path)))
    spec = load_run_spec(p)
    assert isinstance(spec.backbone, BackboneRef)
    assert spec.erase == ["Andy Warhol"]


def test_example_yaml_validates() -> None:
    example_path = Path(__file__).resolve().parents[1] / "methods" / "_example.yaml"
    raw = yaml.safe_load(example_path.read_text())
    entry = MethodEntry.model_validate(raw)
    assert entry.id == "_example"
    assert entry.status == "planned"


def test_done_json_roundtrip() -> None:
    done = Done(
        method="uce",
        spec={"method": "uce"},
        spec_sha256="abc",
        seeds={"main": 0},
        git_sha=None,
        git_dirty_diff_sha256=None,
        versions={"torch": "2.14.1+cpu"},
        base_component_sha256s={"unet": "123"},
        output_files={"edited.safetensors": OutputFileInfo(bytes=10, sha256="def")},
        device="cpu",
        gpu_product=None,
        gpu_count=0,
        host="localhost",
        pod_uid=None,
        seconds={"load": 0.1, "edit_or_train": 0.2, "save": 0.1, "total": 0.4},
        peak_vram_gb=0.0,
        status="ok",
    )
    loaded = Done.model_validate_json(done.model_dump_json())
    assert loaded == done
