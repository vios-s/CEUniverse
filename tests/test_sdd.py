# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for SDD: non-zero gradient fix, step & EMA parity, frozen invariance, and runner."""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from ceu.methods import sdd
from ceu.ops.params import configure_trainable_params
from ceu.ops.targets import make_esd_ddim_scheduler
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.sdd_reference import reference_sdd_step


def test_sdd_nonzero_gradient_fixes_double_detach_bug(fresh_tiny_bb) -> None:
    bb = fresh_tiny_bb
    _, params = configure_trainable_params(bb, "xattn")
    ema = copy.deepcopy(bb.unet).eval()
    ema.requires_grad_(False)
    sched = make_esd_ddim_scheduler(bb.scheduler.config, 6, bb.device)

    u = bb.encode([""], grad=False).tokens
    e = bb.encode(["nudity"], grad=False).tokens
    z_T = torch.randn(1, 4, 8, 8)

    loss, _ = sdd.sdd_train_step(
        bb.unet,
        ema,
        sched,
        uncond_tokens=u,
        erase_tokens=e,
        anchor_tokens=u,
        latents_z_T=z_T,
        stop_index=2,
        precomputed_timestep=torch.tensor([500], dtype=torch.long),
    )
    assert loss.requires_grad
    loss.backward()
    total_grad = sum(p.grad.abs().sum().item() for p in params if p.grad is not None)
    assert total_grad > 0.0


def test_sdd_multi_step_and_ema_parity_vs_reference(fresh_tiny_bb) -> None:
    bb_ceu = fresh_tiny_bb
    bb_ref = copy.deepcopy(bb_ceu)
    names, p_ceu = configure_trainable_params(bb_ceu, "xattn")
    _, p_ref = configure_trainable_params(bb_ref, "xattn")
    ema_ceu = copy.deepcopy(bb_ceu.unet).eval()
    ema_ref = copy.deepcopy(bb_ref.unet).eval()
    ema_ceu.requires_grad_(False)
    ema_ref.requires_grad_(False)

    opt_ceu = torch.optim.AdamW(p_ceu, lr=1e-4, weight_decay=1e-2)
    opt_ref = torch.optim.AdamW(p_ref, lr=1e-4, weight_decay=1e-2)
    sched_ceu = make_esd_ddim_scheduler(bb_ceu.scheduler.config, 6, bb_ceu.device)
    sched_ref = make_esd_ddim_scheduler(bb_ref.scheduler.config, 6, bb_ref.device)

    u = bb_ceu.encode([""], grad=False).tokens
    e = bb_ceu.encode(["van gogh"], grad=False).tokens
    a = bb_ceu.encode(["a painting"], grad=False).tokens

    ema_decay = 0.998
    rel_names = [n.removeprefix("unet.") for n in names]
    stu_map_c = dict(bb_ceu.unet.named_parameters())
    ema_map_c = dict(ema_ceu.named_parameters())
    stu_map_r = dict(bb_ref.unet.named_parameters())
    ema_map_r = dict(ema_ref.named_parameters())

    for step in range(3):
        z_T = torch.randn(1, 4, 8, 8)
        t_ddpm = torch.tensor([200 + 150 * step], dtype=torch.long)
        stop_idx = step % 3

        l_c, _ = sdd.sdd_train_step(
            bb_ceu.unet,
            ema_ceu,
            sched_ceu,
            uncond_tokens=u,
            erase_tokens=e,
            anchor_tokens=a,
            latents_z_T=z_T,
            stop_index=stop_idx,
            guidance_scale=5.0,
            precomputed_timestep=t_ddpm,
        )
        l_r, _, _ = reference_sdd_step(
            bb_ref.unet,
            ema_ref,
            sched_ref,
            uncond_emb=u,
            erase_emb=e,
            anchor_emb=a,
            z_T=z_T,
            stop_index=stop_idx,
            t_ddpm=t_ddpm,
            start_guidance=5.0,
        )
        assert abs(float(l_c.item()) - float(l_r.item())) < 1e-7

        opt_ceu.zero_grad(set_to_none=True)
        opt_ref.zero_grad(set_to_none=True)
        l_c.backward()
        l_r.backward()
        torch.nn.utils.clip_grad_norm_(p_ceu, 1.0)
        torch.nn.utils.clip_grad_norm_(p_ref, 1.0)
        opt_ceu.step()
        opt_ref.step()

        with torch.no_grad():
            for rn in rel_names:
                ema_map_c[rn].data.mul_(ema_decay).add_(stu_map_c[rn].detach().data, alpha=1.0 - ema_decay)
                ema_map_r[rn].data.mul_(ema_decay).add_(stu_map_r[rn].detach().data, alpha=1.0 - ema_decay)

    max_diff = max(
        (ema_map_c[rn].detach() - ema_map_r[rn].detach()).abs().max().item()
        for rn in rel_names
    )
    assert max_diff < 1e-6


def test_sdd_runner_modes_and_frozen_invariant(tiny_dir: Path, tmp_path: Path) -> None:
    for mode in ("iterative", "random", "composite", "sequential"):
        out = tmp_path / f"sdd_{mode}"
        spec = RunSpec.model_validate(
            {
                "method": "sdd",
                "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
                "erase": ["nudity", "church"],
                "anchor": "person",
                "hparams": {
                    "selector": "xattn",
                    "steps": 4,
                    "ddim_steps": 4,
                    "lr": 1e-3,
                    "ema_decay": 0.9,
                    "multi_concept_mode": mode,
                },
                "seed": 7,
                "device": "cpu",
                "out_dir": str(out),
            }
        )
        done = run_spec(spec)
        loaded = Done.model_validate_json((out / "DONE.json").read_text())
        assert loaded.status == "ok"
        assert done.metrics["max_frozen_abs_diff"] == 0.0
        assert done.metrics["n_changed"] > 0

    # Deterministic re-run check with same seed
    out2 = tmp_path / "sdd_random_2"
    spec2 = RunSpec.model_validate(
        {
            "method": "sdd",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["nudity", "church"],
            "anchor": "person",
            "hparams": {
                "selector": "xattn",
                "steps": 4,
                "ddim_steps": 4,
                "lr": 1e-3,
                "ema_decay": 0.9,
                "multi_concept_mode": "random",
            },
            "seed": 7,
            "device": "cpu",
            "out_dir": str(out2),
        }
    )
    done_a = Done.model_validate_json((tmp_path / "sdd_random" / "DONE.json").read_text())
    done_b = run_spec(spec2)
    assert done_a.output_files["edited.safetensors"].sha256 == done_b.output_files["edited.safetensors"].sha256
