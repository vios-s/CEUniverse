# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for RACE: PGD bounded attack, Lasso loss & grad parity, and Runner delta."""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from ceu.methods import race
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.race_reference import reference_race_step


def test_race_pgd_bound_and_lasso_grad_parity(fresh_tiny_bb) -> None:
    bb_c = fresh_tiny_bb
    bb_r = copy.deepcopy(bb_c)

    z = torch.randn(1, 4, 8, 8)
    t = torch.tensor([500])
    target_noise = torch.randn_like(z)
    emb_0 = bb_c.encode([""]).tokens
    emb_p = bb_c.encode(["cat"]).tokens
    emb_min, emb_max = emb_p.min(), emb_p.max()

    adv_emb = race.race_pgd_attack(
        bb_c.unet,
        z,
        t,
        emb_p,
        target_noise,
        emb_min=emb_min,
        emb_max=emb_max,
        num_iter=3,
        epsilon=0.05,
        generator=torch.Generator().manual_seed(0),
    )
    assert adv_emb.shape == emb_p.shape
    assert float((adv_emb - emb_p).abs().max().item()) <= 0.05 + 1e-6
    assert float(adv_emb.min().item()) >= float(emb_min.item()) - 1e-6
    assert float(adv_emb.max().item()) <= float(emb_max.item()) + 1e-6

    # Lasso loss + grad parity
    p_c = list(bb_c.unet.parameters())
    p_r = list(bb_r.unet.parameters())
    orig_c = [p.detach().clone() + 0.02 for p in p_c]
    orig_r = [p.detach().clone() for p in orig_c]

    with torch.no_grad():
        e0 = bb_c.unet(z, t, encoder_hidden_states=emb_0).sample
        ep = bb_c.unet(z, t, encoder_hidden_states=emb_p).sample

    en_c = bb_c.unet(z, t, encoder_hidden_states=adv_emb).sample
    en_r = bb_r.unet(z, t, encoder_hidden_states=adv_emb).sample
    loss_c = race.compute_race_loss(
        e_n=en_c,
        e_0=e0,
        e_p=ep,
        negative_guidance=1.0,
        trainable_params=p_c,
        orig_params=orig_c,
        lasso=True,
        lasso_lambda=0.1,
    )
    loss_r = reference_race_step(
        bb_r.unet,
        e0,
        ep,
        en_r,
        negative_guidance=1.0,
        params=p_r,
        orig_params=orig_r,
        lasso=True,
        lasso_lambda=0.1,
    )
    assert abs(loss_c.item() - loss_r.item()) < 1e-6
    loss_c.backward()
    loss_r.backward()
    for pc, pr in zip(p_c, p_r):
        assert torch.allclose(pc.grad, pr.grad, atol=1e-6)


def test_race_runner_with_adv_and_lasso(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_race"
    spec = RunSpec.model_validate(
        {
            "method": "race",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "seed": 19,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {
                "selector": "xattn",
                "iterations": 2,
                "adv_train": True,
                "pgd_steps": 2,
                "epsilon": 0.05,
                "lasso": True,
                "ddim_steps": 4,
            },
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "edited.safetensors").is_file()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_changed"] > 0
