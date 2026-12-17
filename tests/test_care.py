# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for CARE: compositional projection parity and two-stage Runner delta."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.methods import care
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.care_reference import reference_care_compositional_guidance


def test_care_compositional_guidance_and_loss_parity() -> None:
    torch.manual_seed(0)
    pred_u = torch.randn(1, 4, 8, 8)
    pred_c1 = torch.randn(1, 4, 8, 8)
    pred_c2 = torch.randn(1, 4, 8, 8)
    pred_a = torch.randn(1, 4, 8, 8)

    c_ceu = care.normalized_compositional_guidance(
        [pred_c1, pred_c2, pred_a], pred_u, [-3.0, -3.0, 3.0], eta=0.8
    )
    c_ref = reference_care_compositional_guidance(
        [pred_c1, pred_c2, pred_a], pred_u, [-3.0, -3.0, 3.0], eta=0.8
    )
    assert torch.allclose(c_ceu, c_ref, atol=1e-5)

    s_neg = torch.randn(1, 4, 8, 8, requires_grad=True)
    s_ret = torch.randn(1, 4, 8, 8, requires_grad=True)
    ret_ref = torch.randn(1, 4, 8, 8)
    loss_c, le, lr = care.compute_care_loss(s_neg, c_ceu, s_ret, ret_ref, retain_weight=0.5)
    loss_r = (
        torch.nn.functional.mse_loss(s_neg, c_ref)
        + 0.5 * torch.nn.functional.mse_loss(s_ret, ret_ref)
    )
    assert torch.allclose(loss_c, loss_r, atol=1e-6) and float(le) >= 0.0 and float(lr) >= 0.0
    loss_c.backward()
    assert s_neg.grad is not None and s_ret.grad is not None


def test_care_runner_delta_and_zero_frozen_diff(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_care"
    spec = RunSpec.model_validate(
        {
            "method": "care",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "anchor": "dog",
            "preserve": ["tree"],
            "seed": 72,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {
                "selector": "xattn",
                "iterations": 3,
                "ddim_steps": 6,
                "iti_rounds": 1,
                "iti_erase_steps": 2,
                "ti_steps": 2,
                "initializer_prompt": "x",  # one token in the tiny vocabulary
                "num_gallery_images": 2,
                "gallery_sampling_steps": 2,
            },
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "edited.safetensors").is_file()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_changed"] > 0 and done.metrics["n_adv_tokens"] == 1
