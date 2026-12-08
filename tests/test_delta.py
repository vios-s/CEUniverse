# MIT License — Copyright (c) 2026 CEUniverse authors
"""Tests for delta persistence, strict base-hash checks, and dtype preservation."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from ceu.backbones.base import load_backbone
from ceu.spec import BackboneRef


def test_delta_save_load_roundtrip(tiny_dir: Path, fresh_tiny_bb, tmp_path: Path) -> None:
    targets = fresh_tiny_bb.edit_targets("text_kv")
    edited_keys: list[str] = []
    with torch.no_grad():
        for name, mod in targets.items():
            mod.weight.add_(0.125)
            edited_keys.append(f"unet.{name}.weight")

    delta_dir = tmp_path / "delta_out"
    delta_dir.mkdir()
    fresh_tiny_bb.save_delta(delta_dir, edited_keys)

    saved_tensors = load_file(str(delta_dir / "edited.safetensors"))
    assert set(saved_tensors.keys()) == set(edited_keys)

    reloaded = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    reloaded.load_delta(delta_dir, strict_base=True)
    for name, mod in reloaded.edit_targets("text_kv").items():
        assert torch.equal(mod.weight, targets[name].weight)


def test_delta_strict_base_hash_mismatch_raises(tiny_dir: Path, fresh_tiny_bb, tmp_path: Path) -> None:
    delta_dir = tmp_path / "delta_bad_hash"
    delta_dir.mkdir()
    keys = [f"unet.{n}.weight" for n in fresh_tiny_bb.edit_targets("text_kv")]
    fresh_tiny_bb.save_delta(delta_dir, keys)

    meta_path = delta_dir / "delta.json"
    meta = json.loads(meta_path.read_text())
    meta["base_component_sha256"]["unet"] = "0" * 64
    meta_path.write_text(json.dumps(meta))

    other = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    with pytest.raises(ValueError, match="hash mismatch"):
        other.load_delta(delta_dir, strict_base=True)


def test_delta_preserves_dtype(tiny_dir: Path, tmp_path: Path) -> None:
    bb16 = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float16"), device="cpu")
    targets = bb16.edit_targets("text_kv")
    keys = [f"unet.{n}.weight" for n in targets]
    with torch.no_grad():
        for mod in targets.values():
            mod.weight.add_(0.01)

    delta_dir = tmp_path / "delta_fp16"
    delta_dir.mkdir()
    bb16.save_delta(delta_dir, keys)

    saved = load_file(str(delta_dir / "edited.safetensors"))
    assert all(v.dtype == torch.float16 for v in saved.values())

    bb16_reloaded = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float16"), device="cpu")
    bb16_reloaded.load_delta(delta_dir, strict_base=True)
    for mod in bb16_reloaded.edit_targets("text_kv").values():
        assert mod.weight.dtype == torch.float16
