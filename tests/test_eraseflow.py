# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for EraseFlow: DDIM logprob parity, TB loss gradient parity, switch_epoch, and LoRA Runner."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
from diffusers import DDIMScheduler

from ceu.methods import eraseflow
from ceu.ops.lora import attach_peft_lora
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.eraseflow_reference import (
    reference_ddim_step_with_logprob,
    reference_eraseflow_loss,
)


def test_ddim_step_with_logprob_parity(fresh_tiny_bb) -> None:
    sched = DDIMScheduler.from_config(fresh_tiny_bb.scheduler.config)
    sched.set_timesteps(10, device="cpu")
    t = sched.timesteps[2].repeat(2)
    x_t = torch.randn(2, 4, 8, 8)
    x_prev = torch.randn(2, 4, 8, 8)
    eps = torch.randn(2, 4, 8, 8, requires_grad=True)

    s_ceu, pf_ceu, pb_ceu = eraseflow.ddim_step_with_logprob(
        sched, eps, t, x_t, eta=1.0, prev_sample=x_prev, calculate_pb=True
    )
    _, pf_ref, pb_ref = reference_ddim_step_with_logprob(
        sched, eps, t, x_t, eta=1.0, prev_sample=x_prev, calculate_pb=True
    )
    assert s_ceu.shape == x_t.shape
    assert torch.allclose(pf_ceu, pf_ref, atol=1e-6)
    assert torch.allclose(pb_ceu, pb_ref, atol=1e-6)

    # Terminal step t=0 guard: finite values and no NaN
    t_zero = torch.tensor([0, 0], dtype=torch.long)
    _, pf_z, pb_z = eraseflow.ddim_step_with_logprob(
        sched, eps, t_zero, x_t, eta=1.0, prev_sample=x_prev, calculate_pb=True
    )
    assert torch.isfinite(pf_z).all() and torch.isfinite(pb_z).all()


def test_eraseflow_step_and_z_model_parity(fresh_tiny_bb) -> None:
    bb_c = fresh_tiny_bb
    bb_r = copy.deepcopy(bb_c)
    peft_c = attach_peft_lora(
        bb_c.unet, ["to_q", "to_k", "to_v", "to_out.0"], rank=2, lora_alpha=2, init_lora_weights="gaussian"
    )
    peft_r = attach_peft_lora(
        bb_r.unet, ["to_q", "to_k", "to_v", "to_out.0"], rank=2, lora_alpha=2, init_lora_weights="gaussian"
    )
    peft_r.load_state_dict(peft_c.state_dict())

    z_c = torch.nn.Parameter(torch.tensor(-0.1953))
    z_r = torch.nn.Parameter(torch.tensor(-0.1953))
    p_c = [p for p in peft_c.parameters() if p.requires_grad]
    p_r = [p for p in peft_r.parameters() if p.requires_grad]
    opt_c = torch.optim.AdamW([{"params": p_c, "lr": 3e-4}, {"params": [z_c], "lr": 3e-4}])
    opt_r = torch.optim.AdamW([{"params": p_r, "lr": 3e-4}, {"params": [z_r], "lr": 3e-4}])

    sched = DDIMScheduler.from_config(bb_c.scheduler.config)
    sched.set_timesteps(6, device="cpu")
    u_tok = bb_c.encode([""], grad=False).tokens
    e_tok = bb_c.encode(["nudity"], grad=False).tokens
    latents = torch.randn(1, 6, 4, 8, 8)
    next_latents = torch.randn(1, 6, 4, 8, 8)
    ts = sched.timesteps.unsqueeze(0)
    indices = [0, 3, 4, 5]

    for _ in range(2):
        l_c = eraseflow.eraseflow_trajectory_loss(
            peft_c,
            sched,
            z_c,
            latents=latents,
            next_latents=next_latents,
            timesteps=ts,
            erase_tokens=e_tok,
            uncond_tokens=u_tok,
            indices=indices,
        )
        l_r = reference_eraseflow_loss(
            peft_r,
            sched,
            z_r,
            latents=latents,
            next_latents=next_latents,
            timesteps=ts,
            erase_emb=e_tok,
            uncond_emb=u_tok,
            indices=indices,
        )
        assert float(l_c.item()) == pytest.approx(float(l_r.item()), rel=1e-6)

        opt_c.zero_grad(set_to_none=True)
        opt_r.zero_grad(set_to_none=True)
        l_c.backward()
        l_r.backward()
        opt_c.step()
        opt_r.step()

    assert abs(float(z_c.item()) - float(z_r.item())) < 1e-6
    max_diff = max((a.detach() - b.detach()).abs().max().item() for a, b in zip(p_c, p_r))
    assert max_diff < 1e-6


def test_eraseflow_runner_lora_and_merged_delta_artifacts(tiny_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "ef_run"
    spec = RunSpec.model_validate(
        {
            "method": "eraseflow",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["nudity"],
            "anchor": "person",
            "hparams": {
                "lora_rank": 2,
                "lora_alpha": 2,
                "num_epochs": 3,
                "switch_epoch": 1,
                "num_steps": 4,
                "early_pool": 2,
                "early_substeps": 1,
                "late_substeps": 2,
                "lr": 1e-2,
            },
            "seed": 19,
            "device": "cpu",
            "out_dir": str(out),
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out / "DONE.json").read_text())
    assert loaded.status == "ok"
    assert (out / "lora_adapter" / "adapter_model.safetensors").is_file()
    assert (out / "lora_adapter" / "adapter_config.json").is_file()
    assert (out / "edited.safetensors").is_file()
    assert done.metrics["n_lora_tensors"] > 0
    assert done.metrics["n_merged_edited_keys"] > 0
