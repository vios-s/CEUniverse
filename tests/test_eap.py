# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for EAP: 1D k-means, Gumbel preservation gradient, loss parity, and Runner."""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from ceu.methods import eap
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.eap_reference import reference_eap_losses


def test_eap_clustering_and_x0_loss_parity(fresh_tiny_bb) -> None:
    bb_c = fresh_tiny_bb
    bb_o = copy.deepcopy(bb_c)
    with torch.no_grad():
        for name, param in bb_c.unet.named_parameters():
            if "attn2" in name:
                param.add_(0.05)

    pool = eap.build_candidate_pool(bb_c, preserve=["dog", "tree", "house", "car", "apple"])
    words, pmat = eap.select_eap_preserve_set(
        bb_c, "cat", pool, k_closest=5, num_centers=3, sim_metric="l2"
    )
    assert len(words) == 3
    assert pmat.shape[0] == 3

    logits = torch.full((1, len(words)), 1.0 / len(words), requires_grad=True)
    gen = torch.Generator().manual_seed(11)
    weights = eap.gumbel_softmax_sample(logits, temperature=2.0, hard=True, generator=gen)
    assert abs(float(weights.sum().item()) - 1.0) < 1e-6

    emb_0 = bb_c.encode([""]).tokens
    emb_n = bb_c.encode(["cat"]).tokens
    emb_r = torch.matmul(weights, pmat).reshape(emb_0.shape)

    z = torch.randn(1, 4, 8, 8)
    z_r = torch.randn(1, 4, 8, 8)
    t_ddpm = torch.tensor([500])
    alpha_bar = bb_c.scheduler.alphas_cumprod[500]

    with torch.no_grad():
        e_0 = bb_o.unet(z, t_ddpm, encoder_hidden_states=emb_0).sample
        e_n = bb_o.unet(z, t_ddpm, encoder_hidden_states=emb_n).sample
        e_r = bb_o.unet(z_r, t_ddpm, encoder_hidden_states=emb_r).sample

    e_n_s = bb_c.unet(z, t_ddpm, encoder_hidden_states=emb_n).sample
    e_r_s = bb_c.unet(z_r, t_ddpm, encoder_hidden_states=emb_r).sample
    total_c, _erase_c, pres_c = eap.compute_eap_losses(
        z_n_student=eap.project_x0_from_eps(z, e_n_s, alpha_bar),
        z_r_student=eap.project_x0_from_eps(z_r, e_r_s, alpha_bar),
        z_0_orig=eap.project_x0_from_eps(z, e_0, alpha_bar),
        z_n_orig=eap.project_x0_from_eps(z, e_n, alpha_bar),
        z_r_orig=eap.project_x0_from_eps(z_r, e_r, alpha_bar),
        negative_guidance=1.0,
        preserve_weight=1.0,
    )
    total_r, pres_r = reference_eap_losses(
        bb_c.unet, bb_o.unet, z, z_r, t_ddpm, emb_0, emb_n, emb_r, alpha_bar
    )
    assert abs(total_c.item() - total_r.item()) < 1e-6
    assert abs(pres_c.item() - pres_r.item()) < 1e-6

    # Check gradient flows to logits on adversarial step (-preserve_loss)
    logits.grad = None
    (-pres_c).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert float(logits.grad.abs().max().item()) > 0.0


def test_eap_runner_edits_only_selected_scope(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_eap"
    spec = RunSpec.model_validate(
        {
            "method": "eap",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "preserve": ["dog", "tree", "house", "car"],
            "seed": 13,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {
                "selector": "xattn",
                "iterations": 2,
                "pgd_num_steps": 2,
                "ddim_steps": 4,
                "gumbel_k_closest": 4,
                "gumbel_num_centers": 3,
            },
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "edited.safetensors").exists()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_edited_tensors"] > 0
    assert done.metrics["n_changed"] > 0
