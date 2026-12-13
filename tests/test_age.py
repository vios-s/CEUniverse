# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for AGE: top-k sparse Gumbel-Softmax, primal/dual loss & grad parity, Runner."""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from ceu.methods import age
from ceu.methods.eap import build_candidate_pool, project_x0_from_eps, select_eap_preserve_set
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.age_reference import reference_age_step


def test_age_sparse_gumbel_and_loss_parity(fresh_tiny_bb) -> None:
    bb_c = fresh_tiny_bb
    bb_o = copy.deepcopy(bb_c)
    with torch.no_grad():
        for name, param in bb_c.unet.named_parameters():
            if "attn2" in name:
                param.add_(0.05)

    pool = build_candidate_pool(bb_c, preserve=["dog", "tree", "house", "car", "apple", "river"])
    words, pmat = select_eap_preserve_set(bb_c, "cat", pool, k_closest=6, num_centers=5)
    logits = torch.full((1, len(words)), 1.0 / len(words), requires_grad=True)
    w = age.age_gumbel_softmax(
        logits, temperature=2.0, hard=0, topk=2, generator=torch.Generator().manual_seed(5)
    )
    assert abs(float(w.sum().item()) - 1.0) < 1e-6
    assert int((w > 0).sum().item()) <= 2

    emb_c_e = bb_c.encode(["cat"]).tokens
    emb_c_t = torch.matmul(w, pmat).reshape(emb_c_e.shape)
    emb_0 = emb_c_t.clone().detach()

    z_e = torch.randn(1, 4, 8, 8)
    z_t = torch.randn(1, 4, 8, 8)
    t_ddpm = torch.tensor([400])
    ab = bb_c.scheduler.alphas_cumprod[400]

    with torch.no_grad():
        eps_0 = bb_o.unet(z_e, t_ddpm, encoder_hidden_states=emb_0).sample
        eps_eo = bb_o.unet(z_e, t_ddpm, encoder_hidden_states=emb_c_e).sample
        eps_to = bb_o.unet(z_t, t_ddpm, encoder_hidden_states=emb_c_t).sample
    eps_e = bb_c.unet(z_e, t_ddpm, encoder_hidden_states=emb_c_e).sample
    eps_t = bb_c.unet(z_t, t_ddpm, encoder_hidden_states=emb_c_t).sample

    primal_c, dual_c = age.compute_age_step_losses(
        x0_e_student=project_x0_from_eps(z_e, eps_e, ab),
        x0_t_student=project_x0_from_eps(z_t, eps_t, ab),
        x0_0_orig=project_x0_from_eps(z_e, eps_0, ab),
        x0_e_orig=project_x0_from_eps(z_e, eps_eo, ab),
        x0_t_orig=project_x0_from_eps(z_t, eps_to, ab),
        negative_guidance=1.0,
        age_lambda=1.5,
    )
    primal_r, dual_r = reference_age_step(
        bb_c.unet,
        bb_o.unet,
        z_e,
        z_t,
        t_ddpm,
        emb_0,
        emb_c_e,
        emb_c_t,
        ab,
        negative_guidance=1.0,
        age_lambda=1.5,
    )
    assert abs(primal_c.item() - primal_r.item()) < 1e-6
    assert abs(dual_c.item() - dual_r.item()) < 1e-6

    logits.grad = None
    dual_c.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert float(logits.grad.abs().max().item()) > 0.0


def test_age_runner_edits_only_selected_scope(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_age"
    spec = RunSpec.model_validate(
        {
            "method": "age",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "preserve": ["dog", "tree", "house", "car", "apple"],
            "seed": 17,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {
                "selector": "xattn",
                "iterations": 2,
                "pgd_num_steps": 2,
                "ddim_steps": 4,
                "gumbel_k_closest": 5,
                "gumbel_num_centers": 4,
                "gumbel_topk": 2,
            },
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "edited.safetensors").exists()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_changed"] > 0
