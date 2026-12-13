# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for AEGIS: GP Dynamic Gradient Regularization parity and soft-prompt Runner."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.methods import aegis
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.aegis_reference import ReferenceGP


def test_aegis_dgr_gradient_projection_parity() -> None:
    torch.manual_seed(0)
    orig = [torch.randn(4, 4), torch.randn(3, 3)]
    p_ceu = [torch.nn.Parameter(o.clone() + 0.1 * torch.randn_like(o)) for o in orig]
    p_ref = [torch.nn.Parameter(p.detach().clone()) for p in p_ceu]

    dgr_c = aegis.DynamicGradientRegularizer(orig, mu=0.2)
    gp_r = ReferenceGP(orig, mu=0.2)

    for _step in range(3):
        g_vals = [torch.randn_like(p) for p in p_ceu]
        for pc, pr, g in zip(p_ceu, p_ref, g_vals):
            pc.grad = g.clone()
            pr.grad = g.clone()
        dgr_c.step(p_ceu)
        gp_r.dgr(p_ref)
        for pc, pr in zip(p_ceu, p_ref):
            assert torch.allclose(pc.grad, pr.grad, atol=1e-6)


def test_aegis_runner_with_attack_and_dgr(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_aegis"
    spec = RunSpec.model_validate(
        {
            "method": "aegis",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "seed": 31,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {
                "selector": "noxattn",
                "iterations": 3,
                "warmup_iter": 1,
                "adv_prompt_update_step": 1,
                "attack_steps": 2,
                "adv_prompt_num": 2,
                "ddim_steps": 4,
            },
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "edited.safetensors").is_file()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_dgr_steps"] == 3
    assert done.metrics["n_changed"] > 0
