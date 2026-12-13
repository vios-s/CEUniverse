# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for TokenErase: MRSA einops parity, slider loss parity, hook toggle, and Runner."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.methods import tokenerase
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.tokenerase_reference import reference_mrsa_mix, reference_tokenerase_loss


def test_tokenerase_mrsa_and_loss_parity() -> None:
    torch.manual_seed(0)
    # 2 batch items x 4 heads = 8, n_tok=16, head_dim=8
    q = torch.randn(8, 16, 8)
    k = torch.randn(8, 16, 8)
    v = torch.randn(8, 16, 8)
    out_c = tokenerase.mrsa_attention_mix(q, k, v, num_heads=4, style_fidelity=0.25)
    out_r = reference_mrsa_mix(q, k, v, num_heads=4, style_fidelity=0.25)
    assert torch.allclose(out_c, out_r, atol=1e-5)

    tp = torch.randn(1, 4, 8, 8, requires_grad=True)
    pp = torch.randn(1, 4, 8, 8)
    np_ = torch.randn(1, 4, 8, 8)
    cl = torch.randn(1, 4, 8, 8, requires_grad=True)
    co = torch.randn(1, 4, 8, 8)
    loss_c, _, _ = tokenerase.compute_tokenerase_loss(tp, pp, np_, scale=2.0, coco_learned=cl, coco_orig=co, reg_weight=0.5)
    loss_r = reference_tokenerase_loss(tp, pp, np_, scale=2.0, coco_l=cl, coco_o=co, reg_w=0.5)
    assert torch.allclose(loss_c, loss_r, atol=1e-6)
    loss_c.backward()
    assert tp.grad is not None and cl.grad is not None


def test_tokenerase_runner_hook_config_and_zero_weight_diff(
    fresh_tiny_bb,
    tiny_dir: Path,
    tmp_path: Path,
) -> None:
    bb = fresh_tiny_bb
    before_tok = bb.encode(["cat"]).tokens.detach().clone()

    import logging

    hp = tokenerase.HParams(iterations=3, ddim_steps=6, enable_mrsa=True)
    spec_mem = RunSpec.model_validate(
        {
            "method": "tokenerase",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "anchor": "dog",
            "preserve": ["tree"],
            "seed": 74,
            "device": "cpu",
            "out_dir": str(tmp_path / "mem"),
        }
    )
    res = tokenerase.run(bb, spec_mem, hp, logging.getLogger("test_te"))
    assert res["metrics"]["max_frozen_abs_diff"] == 0.0
    hooked = bb.encode(["cat"]).tokens.detach().clone()
    assert not torch.allclose(hooked, before_tok, atol=1e-5)
    assert tokenerase.remove_tokenerase_hooks(bb) == 1
    assert torch.allclose(bb.encode(["cat"]).tokens, before_tok, atol=1e-6)

    out_dir = tmp_path / "run_tokenerase"
    spec = RunSpec.model_validate(
        {
            "method": "tokenerase",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "anchor": "dog",
            "preserve": ["tree"],
            "seed": 74,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {"iterations": 3, "ddim_steps": 6},
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "hook_config.json").is_file()
    assert (out_dir / "hook_tensors.safetensors").is_file()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
