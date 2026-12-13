# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for EraseAnything: differentiable FLUX attention capture, loss parity, and Runner LoRA."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.methods import eraseanything
from ceu.ops.attention import capture_flux_cross_attention
from ceu.ops.lora import attach_peft_lora
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.eraseanything_reference import reference_eraseanything_loss


def test_eraseanything_flux_attention_capture_and_loss_parity(fresh_tiny_flux_bb) -> None:
    bb = fresh_tiny_flux_bb
    shape, img_ids = bb.default_packed_latent_shape(1)
    torch.manual_seed(0)
    x = torch.randn(shape)
    c_e = bb.encode(["cat"], grad=False)
    c_a = bb.encode(["dog"], grad=False)
    c_e.extras["img_ids"] = img_ids
    c_a.extras["img_ids"] = img_ids

    peft_tr = attach_peft_lora(
        bb.transformer,
        target_modules=["to_q", "to_k", "add_q_proj", "add_k_proj"],
        rank=2,
        lora_alpha=2,
        init_lora_weights="gaussian",
    )
    bb.transformer = peft_tr
    t = torch.tensor([500.0])

    with torch.no_grad():
        v_raw = bb.predict(x, t, c_e, guidance=3.5)
    with capture_flux_cross_attention(peft_tr) as attn_maps:
        v_cap = bb.predict(x, t, c_e, guidance=3.5)

    assert len(attn_maps) > 0
    assert torch.allclose(v_cap, v_raw, atol=1e-5)

    loss_c, _lf, _la, _lp = eraseanything.compute_eraseanything_loss(
        v_cap, v_raw * 0.5, v_raw * 1.2, attn_maps, c_e.mask, attn_reg_weight=0.1, preserve_weight=0.5
    )
    loss_r = reference_eraseanything_loss(
        v_cap.detach().clone().requires_grad_(False),
        v_raw * 0.5,
        v_raw * 1.2,
        list(attn_maps.values()),
        c_e.mask,
        attn_w=0.1,
        pres_w=0.5,
    )
    assert torch.allclose(loss_c, loss_r, atol=1e-6)
    loss_c.backward()
    grads = [p.grad.abs().sum().item() for p in peft_tr.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0 and max(grads) > 0.0


def test_eraseanything_runner_flux_lora_and_zero_frozen_diff(
    tiny_flux_dir: Path, tmp_path: Path
) -> None:
    out_dir = tmp_path / "run_eraseanything"
    spec = RunSpec.model_validate(
        {
            "method": "eraseanything",
            "backbone": {"id": "tiny-flux", "path": str(tiny_flux_dir), "dtype": "float32"},
            "erase": ["cat"],
            "anchor": "dog",
            "preserve": ["tree"],
            "seed": 61,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {
                "lora_rank": 2,
                "lora_alpha": 2,
                "init_lora_weights": "gaussian",
                "iterations": 3,
                "adv_steps": 1,
                "sampling_steps": 4,
            },
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "lora_adapter" / "adapter_model.safetensors").is_file()
    assert (out_dir / "lora_adapter" / "adapter_config.json").is_file()
    assert (out_dir / "edited.safetensors").is_file()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_merged_edited_keys"] > 0
