# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for SafetyDPO: DPO loss/accuracy parity, PEFT LoRA export, and strict delta load."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.backbones.base import load_backbone
from ceu.methods import safetydpo
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec
from reference.safetydpo_reference import reference_safetydpo_loss


def test_safetydpo_loss_parity() -> None:
    torch.manual_seed(61)
    mp = torch.randn(4, 4, 8, 8, requires_grad=True)
    rp = torch.randn(4, 4, 8, 8)
    tgt = torch.randn(4, 4, 8, 8)

    l_c, a_c = safetydpo.compute_diffusion_dpo_loss(mp, rp, tgt, beta_dpo=500.0)
    l_r, a_r = reference_safetydpo_loss(mp, rp, tgt, beta_dpo=500.0)
    assert torch.allclose(l_c, l_r, atol=1e-6)
    assert torch.allclose(a_c, a_r, atol=1e-6)
    l_c.backward()
    assert mp.grad is not None and torch.isfinite(mp.grad).all()


def test_safetydpo_runner_and_lora_export(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_safetydpo"
    spec = RunSpec.model_validate(
        {
            "method": "safetydpo",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "anchor": "dog",
            "preserve": ["a scenic mountain"],
            "seed": 62,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {"lora_rank": 2, "lora_alpha": 2, "steps": 6, "lr": 1e-2, "pair_pool_size": 1, "ddim_steps": 4},
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "lora_adapter" / "adapter_model.safetensors").is_file()
    assert (out_dir / "lora_adapter" / "adapter_config.json").is_file()
    assert (out_dir / "edited.safetensors").is_file()
    assert done.metrics["max_frozen_abs_diff"] == 0.0

    base_bb = load_backbone(BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32"), device="cpu")
    before = {k: p.clone() for k, p in base_bb.parameters("text_attn").items()}
    base_bb.load_delta(out_dir, strict_base=True)
    after = base_bb.parameters("text_attn")
    assert any(not torch.allclose(before[k], after[k], atol=1e-7) for k in before)
