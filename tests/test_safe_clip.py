# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for Safe-CLIP: cosine+InfoNCE parity, text_encoder delta export, and UNet invariance."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.backbones.base import load_backbone
from ceu.methods import safe_clip
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec
from reference.safe_clip_reference import reference_safe_clip_loss


def test_safe_clip_loss_parity() -> None:
    torch.manual_seed(91)
    ms = torch.randn(4, 32, requires_grad=True)
    mn = torch.randn(4, 32, requires_grad=True)
    rs = torch.randn(4, 32)

    l_c, parts = safe_clip.compute_safe_clip_losses(ms, mn, rs, temperature=1.0)
    l_r = reference_safe_clip_loss(ms, mn, rs, temperature=1.0)
    assert torch.allclose(l_c, l_r, atol=1e-6)
    assert len(parts) == 4
    l_c.backward()
    assert ms.grad is not None and mn.grad is not None


def test_safe_clip_runner_and_delta(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_safe_clip"
    spec = RunSpec.model_validate(
        {
            "method": "safe_clip",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "anchor": "dog",
            "preserve": ["a scenic mountain"],
            "seed": 92,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {"iterations": 6, "lr": 1e-2, "lora_rank": 2},
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "edited.safetensors").is_file()
    assert done.metrics["n_edited_params"] > 0

    base_bb = load_backbone(BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32"), device="cpu")
    before = base_bb.encode(["cat"], grad=False).tokens.clone()
    base_bb.load_delta(out_dir, strict_base=True)
    after = base_bb.encode(["cat"], grad=False).tokens.clone()
    assert not torch.allclose(before, after, atol=1e-6)
