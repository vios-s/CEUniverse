# MIT License — Copyright (c) 2026 CEUniverse authors
"""Offline CPU tests for Mosaic on tiny_flux: InfoNCE parity, bi-level Runner export, strict delta load."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.backbones.base import load_backbone
from ceu.methods import mosaic
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec
from reference.mosaic_reference import reference_mosaic_steer_loss


def test_mosaic_infonce_steer_loss_parity() -> None:
    torch.manual_seed(71)
    unlearn = torch.randn(2, 3, 16, requires_grad=True)
    neg = torch.randn(2, 4, 16)
    irr = [torch.randn(2, 2, 16), torch.randn(2, 5, 16)]

    l_c = mosaic.calculate_steer_loss(unlearn, neg, irr, temperature=0.07)
    l_r = reference_mosaic_steer_loss(unlearn, neg, irr, temperature=0.07)
    assert torch.allclose(l_c, l_r, atol=1e-6)
    l_c.backward()
    assert unlearn.grad is not None and torch.isfinite(unlearn.grad).all()


def test_mosaic_flux_runner_and_delta(tiny_flux_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_mosaic"
    spec = RunSpec.model_validate(
        {
            "method": "mosaic",
            "backbone": {"id": "tiny-flux", "path": str(tiny_flux_dir), "dtype": "float32"},
            "erase": ["cat", "dog"],
            "anchor": "animal",
            "preserve": ["a scenic mountain", "a wooden chair"],
            "seed": 72,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {"lora_rank": 2, "lora_alpha": 2, "steps": 4, "lr": 1e-2, "sampling_steps": 6},
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "lora_adapter" / "adapter_model.safetensors").is_file()
    assert (out_dir / "edited.safetensors").is_file()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_merged_edited_keys"] > 0

    base_bb = load_backbone(BackboneRef(id="tiny-flux", path=tiny_flux_dir, dtype="float32"), device="cpu")
    before = {k: p.clone() for k, p in base_bb.parameters("text_attn").items()}
    base_bb.load_delta(out_dir, strict_base=True)
    after = base_bb.parameters("text_attn")
    assert any(not torch.allclose(before[k], after[k], atol=1e-7) for k in before)
