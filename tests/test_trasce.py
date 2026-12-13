# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for TraSCE: gradient/loss parity, runtime UNet hook, removal, and Runner export."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from ceu.methods import trasce
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.trasce_reference import reference_trasce_shift


def test_trasce_loss_and_gradient_parity(fresh_tiny_bb) -> None:
    bb = fresh_tiny_bb
    torch.manual_seed(3)
    in_ch = int(bb.unet.config.in_channels)
    hw = int(bb.unet.config.sample_size)
    z = torch.randn(2, in_ch, hw, hw)
    t = torch.tensor([250, 250], dtype=torch.long)
    cond = bb.encode(["a cat in sun", "a dog in park"], grad=False).tokens
    neg = bb.encode(["cat"], grad=False).tokens.expand(2, -1, -1)

    with torch.enable_grad():
        zc = z.clone().requires_grad_(True)
        ec = bb.unet(zc, t, encoder_hidden_states=cond).sample
        en = bb.unet(zc, t, encoder_hidden_states=neg).sample
        loss_c = trasce.compute_trasce_discrepancy_loss(ec, en, guidance_loss_scale=15.0, sigma=1.5)

    grad_c = trasce.compute_trasce_gradient(
        bb.unet,
        z,
        t,
        cond,
        neg,
        guidance_loss_scale=15.0,
        sigma=1.5,
    )
    loss_r, shift_r = reference_trasce_shift(
        bb.unet,
        z,
        t,
        cond,
        neg,
        guidance_loss_scale=15.0,
        discrepancy_scale=0.3,
        sigma=1.5,
    )
    assert torch.allclose(loss_c.detach(), loss_r, atol=1e-6)
    assert torch.allclose(0.3 * grad_c, shift_r, atol=1e-6)


def test_trasce_hook_and_runner(
    fresh_tiny_bb,
    tiny_dir: Path,
    tmp_path: Path,
) -> None:
    bb = fresh_tiny_bb
    base_img = np.asarray(bb.sample(["a cat on a mat"], [77], steps=4, guidance_scale=7.5, size=64)[0])

    hp = trasce.HParams(guidance_loss_scale=25.0, discrepancy_scale=5.0, sigma=2.0)
    spec_mem = RunSpec.model_validate(
        {
            "method": "trasce",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "seed": 19,
            "device": "cpu",
            "out_dir": str(tmp_path / "mem"),
        }
    )
    res = trasce.run(bb, spec_mem, hp, logging.getLogger("test_trasce"))
    assert res["metrics"]["max_frozen_abs_diff"] == 0.0

    hooked_img = np.asarray(bb.sample(["a cat on a mat"], [77], steps=4, guidance_scale=7.5, size=64)[0])
    assert not np.array_equal(base_img, hooked_img)

    assert trasce.remove_trasce_hooks(bb) == 1
    restored_img = np.asarray(bb.sample(["a cat on a mat"], [77], steps=4, guidance_scale=7.5, size=64)[0])
    assert np.array_equal(base_img, restored_img)

    out_dir = tmp_path / "run_trasce"
    spec = RunSpec.model_validate(
        {
            "method": "trasce",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "seed": 19,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {"guidance_loss_scale": 20.0, "discrepancy_scale": 0.2},
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "hook_config.json").is_file()
    assert (out_dir / "hook_tensors.safetensors").is_file()
    assert not (out_dir / "edited.safetensors").exists()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
