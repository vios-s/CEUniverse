# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for SPM: target discovery, loss & gradient parity, LA anchors, and LoRA Runner."""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from ceu.methods import spm
from ceu.ops.lora import attach_peft_lora
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.spm_reference import reference_spm_step


def test_spm_target_discovery_and_loss_parity(fresh_tiny_bb) -> None:
    bb_s = fresh_tiny_bb
    bb_t = copy.deepcopy(bb_s)
    targets = spm.find_spm_target_modules(bb_s.unet)
    assert len(targets) > 0
    assert any("proj_in" in t for t in targets)
    assert any("to_q" in t for t in targets)

    peft_s = attach_peft_lora(bb_s.unet, targets, rank=1, lora_alpha=1, init_lora_weights="gaussian")
    # Make non-zero lora_up weights on a separate copy so both active and frozen gradients are non-trivial
    for p in peft_s.parameters():
        if p.requires_grad:
            torch.nn.init.normal_(p, std=0.05)

    peft_r = attach_peft_lora(copy.deepcopy(bb_t.unet), targets, rank=1, lora_alpha=1, init_lora_weights="gaussian")
    peft_r.load_state_dict(peft_s.state_dict())

    latents = torch.randn(1, 4, 8, 8)
    t = torch.tensor(500)
    uncond = bb_s.encode([""]).tokens
    tgt = bb_s.encode(["naked person"]).tokens
    neu = uncond
    au, ac = spm.sample_la_anchors(tgt, uncond, 2, generator=torch.Generator().manual_seed(0))
    assert ac.shape == (2, *tgt.shape[1:])
    assert au.shape == ac.shape

    # Student + teacher via peft.disable_adapter()
    with torch.no_grad():
        with peft_s.disable_adapter():
            pos_l = spm._predict_noise_cfg(peft_s, bb_s.scheduler, t, latents, uncond, tgt, 1.0)
            neu_l = spm._predict_noise_cfg(peft_s, bb_s.scheduler, t, latents, uncond, neu, 1.0)
            anchor_ori = spm._predict_noise_cfg(
                peft_s, bb_s.scheduler, t, latents.repeat(2, 1, 1, 1), au, ac, 1.0
            )
    tgt_l = spm._predict_noise_cfg(peft_s, bb_s.scheduler, t, latents, uncond, tgt, 1.0)
    anchor_stu = spm._predict_noise_cfg(peft_s, bb_s.scheduler, t, latents.repeat(2, 1, 1, 1), au, ac, 1.0)
    loss_ceu, m_ceu = spm.compute_spm_loss(
        target_latents=tgt_l,
        positive_latents=pos_l,
        neutral_latents=neu_l,
        negative_guidance=1.0,
        action="erase_with_la",
        la_strength=10.0,
        anchor_latents=anchor_stu,
        anchor_latents_ori=anchor_ori,
    )

    loss_ref, m_ref = reference_spm_step(
        peft_r,
        bb_t.unet,
        bb_t.scheduler,
        t,
        latents,
        tgt,
        tgt,
        neu,
        uncond,
        au,
        ac,
        train_guidance_scale=1.0,
        negative_guidance=1.0,
        la_strength=10.0,
    )
    assert abs(loss_ceu.item() - loss_ref.item()) < 1e-6
    assert abs(m_ceu["anchoring"] - m_ref["anchoring"]) < 1e-6

    loss_ceu.backward()
    loss_ref.backward()
    grads_c = [p.grad for p in peft_s.parameters() if p.requires_grad]
    grads_r = [p.grad for p in peft_r.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().max() > 0 for g in grads_c)
    for gc, gr in zip(grads_c, grads_r):
        assert torch.allclose(gc, gr, atol=1e-6)


def test_spm_runner_outputs_lora_and_merged_delta(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_spm"
    spec = RunSpec.model_validate(
        {
            "method": "spm",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "anchor": "",
            "seed": 7,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {
                "rank": 1,
                "alpha": 1.0,
                "action": "erase_with_la",
                "iterations": 3,
                "lr_warmup_steps": 1,
                "max_denoising_steps": 3,
                "batch_size": 1,
                "sampling_batch_size": 2,
                "la_strength": 10.0,
            },
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "edited.safetensors").exists()
    assert (out_dir / "lora_adapter" / "adapter_model.safetensors").exists()
    assert (out_dir / "lora_adapter" / "adapter_config.json").exists()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_edited_tensors"] > 0
    assert done.metrics["n_lora_tensors"] == 2 * done.metrics["n_target_modules"]
