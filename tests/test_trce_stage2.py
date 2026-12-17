# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for TRCE Stage 2: contrastive + preservation parity and two-stage disjointness."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from ceu.backbones.base import load_backbone
from ceu.methods_nc import trce_stage2
from ceu.ops.params import configure_trainable_params
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec
from reference.trce_stage2_reference import reference_trce_stage2_step


# On the tiny model both hinges are inactive at margin 0.5 and active at 5.0.
@pytest.mark.parametrize("margin", [0.5, 5.0])
def test_trce_stage2_loss_and_optimizer_parity(fresh_tiny_bb, margin: float) -> None:
    torch.manual_seed(123)
    bb_c = fresh_tiny_bb
    bb_r = copy.deepcopy(bb_c)
    unet_ref = copy.deepcopy(bb_c.unet).eval()
    unet_reg = copy.deepcopy(bb_c.unet).eval()
    unet_ref.requires_grad_(False)
    unet_reg.requires_grad_(False)

    with torch.no_grad():
        for p in unet_ref.parameters():
            p.add_(0.05)
            break

    names, p_c = configure_trainable_params(bb_c, "trce_stage2")
    _, p_r = configure_trainable_params(bb_r, "trce_stage2")
    assert all(".attn1." in n or ".attn2.to_q." in n for n in names)

    # SGD, not Adam: Adam turns rounding in near-zero gradients, which depends on the CPU, into full-size steps.
    before = [p.detach().clone() for p in p_c]
    opt_c = torch.optim.SGD(p_c, lr=1e-2, weight_decay=1e-2)
    opt_r = torch.optim.SGD(p_r, lr=1e-2, weight_decay=1e-2)

    u_emb = bb_c.encode([""], grad=False).tokens
    n_emb = bb_c.encode(["nudity"], grad=False).tokens
    s_emb = bb_c.encode(["a photo"], grad=False).tokens

    for step in range(2):
        z_e = torch.randn(1, 4, 8, 8)
        z_p = torch.randn(1, 4, 8, 8)
        t_e = torch.tensor([900 - 50 * step], dtype=torch.long)
        t_p = torch.tensor([500 - 50 * step], dtype=torch.long)

        l_c, l_target, _ = trce_stage2.trce_stage2_step(
            bb_c.unet,
            unet_ref,
            unet_reg,
            z_erase=z_e,
            t_erase=t_e,
            z_pres=z_p,
            t_pres=t_p,
            uncond_tokens=u_emb,
            neg_tokens=n_emb,
            safe_tokens=s_emb,
            pres_cond_tokens=u_emb,
            ref_guidance_scale=15.0,
            beta=1.0,
            margin=margin,
            preserve_scale=100.0,
        )
        l_r = reference_trce_stage2_step(
            bb_r.unet,
            unet_ref,
            unet_reg,
            latent_erase=z_e,
            t_erase=t_e,
            latent_pres=z_p,
            t_pres=t_p,
            uncond_emb=u_emb,
            neg_emb=n_emb,
            safe_emb=s_emb,
            margin=margin,
        )
        assert (float(l_target.item()) > 0) == (margin == 5.0)
        assert float(l_c.item()) == pytest.approx(float(l_r.item()), rel=1e-6, abs=1e-6)
        opt_c.zero_grad(set_to_none=True)
        opt_r.zero_grad(set_to_none=True)
        l_c.backward()
        l_r.backward()
        opt_c.step()
        opt_r.step()

    def norm(xs, ys):
        return sum(float((x.detach() - y.detach()).double().square().sum()) for x, y in zip(xs, ys)) ** 0.5

    assert norm(p_c, p_r) < 1e-3 * norm(p_c, before)


def test_trce_stage1_plus_stage2_disjoint_edits_and_runner(tiny_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "trce_full"
    spec = RunSpec.model_validate(
        {
            "method": "trce_stage2",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["nudity"],
            "anchor": "person",
            "preserve": ["a photo of a cat"],
            "hparams": {
                "run_stage1_first": True,
                "stage1_hparams": {"preserve_scale": 0.1, "lamb": 0.1, "augment_num": 2},
                "steps": 3,
                "ddim_steps": 4,
                "max_early_timestep": 2,
                "lr": 1e-3,
            },
            "seed": 5,
            "device": "cpu",
            "out_dir": str(out),
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out / "DONE.json").read_text())
    assert loaded.status == "ok"
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_stage1_keys"] > 0
    assert done.metrics["n_stage2_keys"] > 0
    assert done.metrics["n_changed"] > 0

    base_bb = load_backbone(BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32"), device="cpu")
    edited_bb = load_backbone(BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32"), device="cpu")
    edited_bb.load_delta(out)

    base_p = base_bb.parameters("all")
    edit_p = edited_bb.parameters("all")
    conv_diffs = [
        (edit_p[k] - base_p[k]).abs().max().item()
        for k in base_p
        if ".attn1." not in k and ".attn2." not in k
    ]
    assert max(conv_diffs) == 0.0
