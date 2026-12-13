# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for Concept Ablation (AC): parity, spatial masking, frozen invariant, and runner."""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from ceu.methods import ac
from ceu.ops.params import configure_trainable_params
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.ac_reference import reference_ac_step


def test_ac_model_based_and_noise_based_parity(fresh_tiny_bb) -> None:
    for loss_type, model_based in (("model_based", True), ("noise_based", False)):
        bb_ceu = fresh_tiny_bb if loss_type == "model_based" else copy.deepcopy(fresh_tiny_bb)
        bb_ref = copy.deepcopy(bb_ceu)
        names, p_ceu = configure_trainable_params(bb_ceu, "xattn")
        _, p_ref = configure_trainable_params(bb_ref, "xattn")
        opt_c = torch.optim.Adam(p_ceu, lr=1e-4, weight_decay=1e-2)
        opt_r = torch.optim.Adam(p_ref, lr=1e-4, weight_decay=1e-2)

        t_emb = bb_ceu.encode(["a photo of grumpy cat"], grad=False).tokens.repeat(2, 1, 1)
        a_emb = bb_ceu.encode(["a photo of cat"], grad=False).tokens.repeat(2, 1, 1)
        mask = torch.ones(2, 1, 8, 8)
        mask[1, :, :4, :] = 0.0

        for step in range(3):
            z0 = torch.randn(2, 4, 8, 8)
            noise = torch.randn_like(z0)
            ts = torch.tensor([100 + 200 * step, 250 + 100 * step], dtype=torch.long)

            l_c = ac.ac_train_step(
                bb_ceu.unet,
                bb_ceu._ddpm_scheduler,
                z0_batch=z0,
                mask_batch=mask,
                noise=noise,
                timesteps=ts,
                target_tokens=t_emb,
                anchor_tokens=a_emb,
                loss_type=loss_type,
            )
            l_r = reference_ac_step(
                bb_ref.unet,
                bb_ref._ddpm_scheduler,
                latents=z0,
                mask=mask,
                noise=noise,
                timesteps=ts,
                text_embedding=t_emb,
                anchor_embedding=a_emb,
                model_based=model_based,
            )
            assert abs(float(l_c.item()) - float(l_r.item())) < 1e-7
            opt_c.zero_grad(set_to_none=True)
            opt_r.zero_grad(set_to_none=True)
            l_c.backward()
            l_r.backward()
            opt_c.step()
            opt_r.step()

        rel_names = [n.removeprefix("unet.") for n in names]
        m_c = dict(bb_ceu.unet.named_parameters())
        m_r = dict(bb_ref.unet.named_parameters())
        max_diff = max((m_c[rn].detach() - m_r[rn].detach()).abs().max().item() for rn in rel_names)
        assert max_diff < 1e-6


def test_ac_zero_spatial_mask_has_zero_loss(fresh_tiny_bb) -> None:
    bb = fresh_tiny_bb
    configure_trainable_params(bb, "xattn")
    z0 = torch.randn(1, 4, 8, 8)
    mask_zero = torch.zeros(1, 1, 8, 8)
    t_emb = bb.encode(["erase"], grad=False).tokens
    a_emb = bb.encode(["anchor"], grad=False).tokens
    loss = ac.ac_train_step(
        bb.unet,
        bb._ddpm_scheduler,
        z0_batch=z0,
        mask_batch=mask_zero,
        noise=torch.randn_like(z0),
        timesteps=torch.tensor([300], dtype=torch.long),
        target_tokens=t_emb,
        anchor_tokens=a_emb,
    )
    assert float(loss.item()) == 0.0


def test_ac_runner_style_and_object_and_frozen_invariant(tiny_dir: Path, tmp_path: Path) -> None:
    for ctype, use_mask in (("object", True), ("style", False)):
        out = tmp_path / f"ac_{ctype}"
        spec = RunSpec.model_validate(
            {
                "method": "ac",
                "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
                "erase": ["grumpy cat" if ctype == "object" else "van gogh"],
                "anchor": "cat" if ctype == "object" else "",
                "hparams": {
                    "selector": "xattn",
                    "concept_type": ctype,
                    "steps": 3,
                    "batch_size": 2,
                    "num_anchor_samples": 4,
                    "anchor_ddim_steps": 3,
                    "lr": 1e-3,
                    "use_scale_crop_mask": use_mask,
                },
                "seed": 11,
                "device": "cpu",
                "out_dir": str(out),
            }
        )
        done = run_spec(spec)
        loaded = Done.model_validate_json((out / "DONE.json").read_text())
        assert loaded.status == "ok"
        assert done.metrics["max_frozen_abs_diff"] == 0.0
        assert done.metrics["n_changed"] > 0
