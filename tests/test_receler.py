# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for Receler: attention mask localization, regularization parity, and Runner."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.methods import receler
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.receler_reference import reference_receler_reg


def test_receler_mask_and_reg_parity() -> None:
    torch.manual_seed(0)
    b, h, q, k = 1, 4, 16, 8  # 4x4 grid
    probs = torch.softmax(torch.randn(b, h, q, k), dim=-1)
    masks = receler.compute_receler_masks(
        {"down_blocks.0.attentions.0.transformer_blocks.0.attn2": probs},
        [1],
        thres=0.4,
    )
    assert "down_blocks.0.attentions.0" in masks
    assert masks["down_blocks.0.attentions.0"].shape == (1, 4, 4)

    e_out = torch.randn(1, 16, 32, requires_grad=True)
    loss_c = receler.compute_eraser_regularization(
        {"down_blocks.0.attentions.0.transformer_blocks.0.attn2": e_out}, masks
    )
    loss_r = reference_receler_reg(
        {"down_blocks.0.attentions.0.transformer_blocks.0.attn2": e_out}, masks
    )
    assert abs(loss_c.item() - loss_r.item()) < 1e-6


def test_receler_runner_writes_eraser_adapter_without_mutating_base(
    tiny_dir: Path, tmp_path: Path
) -> None:
    out_dir = tmp_path / "run_receler"
    spec = RunSpec.model_validate(
        {
            "method": "receler",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "seed": 23,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {
                "rank": 8,
                "iterations": 2,
                "advrs_iters": 2,
                "num_advrs_prompts": 2,
                "ddim_steps": 4,
            },
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "lora_adapter" / "adapter_model.safetensors").is_file()
    assert (out_dir / "lora_adapter" / "adapter_config.json").is_file()
    assert not (out_dir / "edited.safetensors").exists()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_erasers"] > 0
