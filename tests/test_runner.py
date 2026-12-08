# MIT License — Copyright (c) 2026 CEUniverse authors
"""Tests for atomic runner execution, .partial cleanup, caps rejection, and DONE.json."""
from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from pydantic import BaseModel

import fake_method
from ceu.backbones.base import load_backbone
from ceu.manifest import sha256_file
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec


def _make_spec(tiny_dir: Path, out_dir: Path, **overrides) -> RunSpec:
    data = {
        "method": "fake_method",
        "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
        "erase": ["andy warhol"],
        "anchor": " ",
        "preserve": ["a photo of a cat"],
        "hparams": {"scale": 0.25},
        "seed": 42,
        "device": "cpu",
        "out_dir": str(out_dir),
    }
    data.update(overrides)
    return RunSpec.model_validate(data)


def test_runner_success_and_rerun_guard(tiny_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "run_ok"
    spec = _make_spec(tiny_dir, out)
    done = run_spec(spec, method_module=fake_method)

    assert out.is_dir()
    assert not (tmp_path / "run_ok.partial").exists()
    assert (out / "DONE.json").is_file()
    loaded_done = Done.model_validate_json((out / "DONE.json").read_text())
    assert loaded_done.status == "ok"
    assert loaded_done.seeds == {"main": 42}
    assert loaded_done.spec_sha256 == done.spec_sha256
    for phase in ("load", "edit_or_train", "save", "total"):
        assert phase in loaded_done.seconds

    for rel, info in loaded_done.output_files.items():
        fpath = out / rel
        assert fpath.is_file()
        assert sha256_file(fpath) == info.sha256
        assert fpath.stat().st_size == info.bytes

    # Load edited.safetensors into a fresh backbone and verify weights scaled by 1.25
    base_bb = load_backbone(BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32"), device="cpu")
    edited_bb = load_backbone(BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32"), device="cpu")
    edited_bb.load_delta(out)
    for name, mod in edited_bb.edit_targets("text_kv").items():
        base_w = base_bb.edit_targets("text_kv")[name].weight
        assert torch.allclose(mod.weight, base_w * 1.25, atol=1e-6)

    with pytest.raises(FileExistsError):
        run_spec(spec, method_module=fake_method)


def test_runner_failure_leaves_partial_failed_json(tiny_dir: Path, tmp_path: Path) -> None:
    class BadHParams(BaseModel):
        pass

    def bad_run(bb, spec, hp, log: logging.Logger):
        raise RuntimeError("boom during edit")

    bad_mod = SimpleNamespace(
        CAPS={"multi_erase": True, "preserve": True, "anchor": True},
        HParams=BadHParams,
        run=bad_run,
    )
    out = tmp_path / "run_fail"
    spec = _make_spec(tiny_dir, out, hparams={})
    with pytest.raises(RuntimeError, match="boom during edit"):
        run_spec(spec, method_module=bad_mod)

    assert not out.exists()
    partial = tmp_path / "run_fail.partial"
    assert (partial / "FAILED.json").is_file()
    failed = Done.model_validate_json((partial / "FAILED.json").read_text())
    assert failed.status == "failed"
    assert "boom during edit" in (failed.error or "")


def test_runner_caps_rejection_before_load(tmp_path: Path) -> None:
    no_preserve_mod = SimpleNamespace(
        CAPS={"multi_erase": True, "preserve": False, "anchor": True},
        HParams=fake_method.HParams,
        run=fake_method.run,
    )
    spec = _make_spec(tmp_path / "nonexistent_model", tmp_path / "out_caps", preserve=["a cat"])
    with pytest.raises(ValueError, match="preserve"):
        run_spec(spec, method_module=no_preserve_mod)
    assert not (tmp_path / "out_caps.partial").exists()


def test_runner_deterministic_across_same_seed(tiny_dir: Path, tmp_path: Path) -> None:
    d1 = run_spec(_make_spec(tiny_dir, tmp_path / "r1", seed=7), method_module=fake_method)
    d2 = run_spec(_make_spec(tiny_dir, tmp_path / "r2", seed=7), method_module=fake_method)
    assert d1.output_files["edited.safetensors"].sha256 == d2.output_files["edited.safetensors"].sha256
