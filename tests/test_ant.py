# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for ANT (methods_nc): loss & grad parity, detach_uncond_reg toggle, and Runner."""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from ceu.methods_nc import ant
from ceu.registry import get_method_module
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.ant_reference import reference_ant_loss


def test_ant_registry_isolation_and_loss_grad_parity(fresh_tiny_bb) -> None:
    mod = get_method_module("ant")
    assert mod is ant
    assert "methods_nc" in (ant.__file__ or "")

    bb_c = fresh_tiny_bb
    bb_r = copy.deepcopy(bb_c)
    bb_orig = copy.deepcopy(bb_c)

    z_p = torch.randn(1, 4, 8, 8)
    z_m = torch.randn(1, 4, 8, 8)
    t_p = torch.tensor([800])
    t_m = torch.tensor([200])
    emb_0 = bb_c.encode([""]).tokens
    emb_p = bb_c.encode(["cat"]).tokens

    for detach_flag in (False, True):
        bb_c.unet.zero_grad(set_to_none=True)
        bb_r.unet.zero_grad(set_to_none=True)
        with torch.no_grad():
            e0p = bb_orig.unet(z_p, t_p, encoder_hidden_states=emb_0).sample
            e0m = bb_orig.unet(z_m, t_m, encoder_hidden_states=emb_0).sample
            epp = bb_orig.unet(z_p, t_p, encoder_hidden_states=emb_p).sample
            epm = bb_orig.unet(z_m, t_m, encoder_hidden_states=emb_p).sample

        if detach_flag:
            with torch.no_grad():
                en0p = bb_c.unet(z_p, t_p, encoder_hidden_states=emb_0).sample
                en0m = bb_c.unet(z_m, t_m, encoder_hidden_states=emb_0).sample
        else:
            en0p = bb_c.unet(z_p, t_p, encoder_hidden_states=emb_0).sample
            en0m = bb_c.unet(z_m, t_m, encoder_hidden_states=emb_0).sample

        enp = bb_c.unet(z_p, t_p, encoder_hidden_states=emb_p).sample
        enm = bb_c.unet(z_m, t_m, encoder_hidden_states=emb_p).sample

        loss_c, _ = ant.compute_ant_losses(
            e_n_plus=enp,
            e_n_minus=enm,
            e_n0_plus=en0p,
            e_n0_minus=en0m,
            e_0_plus=e0p,
            e_0_minus=e0m,
            e_p_plus=epp,
            e_p_minus=epm,
            negative_guidance=1.0,
            alpha_1=1.0,
            alpha_2=0.5,
        )
        loss_r = reference_ant_loss(
            bb_r.unet,
            bb_orig.unet,
            z_p,
            z_m,
            t_p,
            t_m,
            emb_0,
            emb_p,
            emb_p,
            detach_uncond_reg=detach_flag,
        )
        assert abs(loss_c.item() - loss_r.item()) < 1e-6
        loss_c.backward()
        loss_r.backward()
        for (_, pc), (_, pr) in zip(bb_c.unet.named_parameters(), bb_r.unet.named_parameters()):
            assert torch.allclose(pc.grad, pr.grad, atol=1e-6)


def test_ant_runner_with_saliency_mask(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_ant"
    spec = RunSpec.model_validate(
        {
            "method": "ant",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "seed": 37,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {
                "selector": "xattn",
                "iterations": 2,
                "ddim_steps": 4,
                "before_step": 2,
                "mask_seeds": [1, 2],
                "mask_prompts": ["cat", "dog"],
                "mask_iterations": 2,
            },
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "edited.safetensors").exists()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["masked"] is True
    # Four maps that keep half each: their intersection is smaller than one map, and only those weights may move.
    assert 0 < done.metrics["mask_share"] < 0.5
    from safetensors.torch import load_file

    from ceu.backbones.base import load_backbone
    from ceu.spec import BackboneRef

    base = dict(load_backbone(BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32"), device="cpu").unet.named_parameters())
    delta = load_file(str(out_dir / "edited.safetensors"))
    moved = sum(int((v != base[k.removeprefix("unet.")]).sum()) for k, v in delta.items())
    assert 0 < moved <= done.metrics["mask_share"] * sum(v.numel() for v in delta.values()) + 1
    assert done.metrics["n_changed"] > 0
