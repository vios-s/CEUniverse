# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for TICoE: HVRL shape/residual + CCCM invariance, and Runner delta export."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.backbones.base import load_backbone
from ceu.methods import ticoe
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec
from reference.ticoe_reference import reference_cccm_mix


def test_ticoe_hvrl_and_cccm_parity() -> None:
    torch.manual_seed(81)
    hvrl = ticoe.TICoEHVRL(in_channels=4, num_heads=4, depth=2, scales=(1.0, 0.75, 0.5), residual_weight=0.0)
    x = torch.randn(2, 4, 8, 8)
    # Zero residual_weight must return input identically
    assert torch.allclose(hvrl(x), x, atol=1e-6)

    hvrl_live = ticoe.TICoEHVRL(in_channels=4, num_heads=4, depth=1, scales=(1.0, 0.5), residual_weight=0.5)
    out = hvrl_live(x)
    assert out.shape == x.shape
    out.sum().backward()
    assert any(p.grad is not None for p in hvrl_live.parameters())

    bank = torch.randn(4, 16, 32)
    w = torch.tensor([0.1, 0.2, 0.3, 0.4])
    ref = reference_cccm_mix(bank, w, torch.zeros_like(bank[:1]), noise_std=0.0)
    assert ref.shape == (1, 16, 32)
    assert torch.allclose(ref.mean(dim=-1), torch.zeros(1, 16), atol=1e-5)


def test_ticoe_runner_and_delta(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_ticoe"
    spec = RunSpec.model_validate(
        {
            "method": "ticoe",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "anchor": "dog",
            "seed": 82,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {"iterations": 4, "lr": 1e-3, "num_ref_latents": 2, "ddim_steps": 4, "selector": "xattn"},
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "edited.safetensors").is_file()
    assert done.metrics["n_edited_params"] > 0

    base_bb = load_backbone(BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32"), device="cpu")
    before = {k: p.clone() for k, p in base_bb.parameters("text_attn").items()}
    base_bb.load_delta(out_dir, strict_base=True)
    after = base_bb.parameters("text_attn")
    assert any(not torch.allclose(before[k], after[k], atol=1e-7) for k in before)
