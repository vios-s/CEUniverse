# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for ACE: surrogate guidance loss parity and Runner PEFT LoRA export."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.methods import ace
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.ace_reference import reference_ace_loss


def test_ace_loss_and_grad_parity() -> None:
    torch.manual_seed(0)
    e_n_0 = torch.randn(1, 4, 8, 8, requires_grad=True)
    e_n = torch.randn(1, 4, 8, 8, requires_grad=True)
    e_prior = torch.randn(2, 4, 8, 8, requires_grad=True)
    e_0 = torch.randn(1, 4, 8, 8)
    e_p = torch.randn(1, 4, 8, 8)
    e_prior_ori = torch.randn(2, 4, 8, 8)
    scales = torch.tensor([0.7, 0.9])

    loss_c, _, _, _ = ace.compute_ace_loss(
        e_n_0, e_n, e_prior, e_0=e_0, e_p=e_p, e_prior_ori=e_prior_ori, clip_scales=scales
    )
    e0_r, en_r, ep_r = (
        e_n_0.detach().clone().requires_grad_(True),
        e_n.detach().clone().requires_grad_(True),
        e_prior.detach().clone().requires_grad_(True),
    )
    loss_r = reference_ace_loss(e0_r, en_r, ep_r, e_0, e_p, e_prior_ori, clip_scales=scales)
    assert torch.allclose(loss_c, loss_r, atol=1e-6)
    loss_c.backward()
    loss_r.backward()
    assert torch.allclose(e_n_0.grad, e0_r.grad, atol=1e-6)
    assert torch.allclose(e_n.grad, en_r.grad, atol=1e-6)
    assert torch.allclose(e_prior.grad, ep_r.grad, atol=1e-6)


def test_ace_runner_lora_and_zero_frozen_diff(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_ace"
    spec = RunSpec.model_validate(
        {
            "method": "ace",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "anchor": "dog",
            "preserve": ["tree", "car"],
            "seed": 71,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {
                "lora_rank": 2,
                "lora_alpha": 2.0,
                "init_lora_weights": "gaussian",
                "iterations": 3,
                "ddim_steps": 6,
            },
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "lora_adapter" / "adapter_model.safetensors").is_file()
    assert (out_dir / "edited.safetensors").is_file()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_merged_edited_keys"] > 0
