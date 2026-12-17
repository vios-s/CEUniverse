# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for LECO against functions retyped from the authors' code."""
from __future__ import annotations

import copy
import logging

import numpy as np
import pytest
import torch

from ceu.backbones.base import load_backbone
from ceu.eval.artifacts import attach_saved_artifact
from ceu.methods import leco
from ceu.runner import run as run_method
from ceu.spec import BackboneRef, RunSpec
from reference import leco_reference as ref

LOG = logging.getLogger("test_leco")
HP = {"iterations": 3, "max_denoising_steps": 4, "resolution": 64, "lr": 1e-2}


@pytest.mark.parametrize("action", ["erase", "enhance"])
def test_loss_matches_upstream(action) -> None:
    t, p, u, n = torch.randn(4, 2, 4, 8, 8).unbind(0)
    torch.testing.assert_close(leco.leco_loss(t, p, u, n, 1.5, action), ref.loss(t, p, u, n, 1.5, action))


def test_training_matches_upstream(fresh_tiny_bb) -> None:
    """Same seed, same LoRA init, same draws: three steps give the same UNet as upstream's loop."""
    bb = fresh_tiny_bb
    ref_unet = copy.deepcopy(bb.unet).requires_grad_(False)
    torch.manual_seed(0)
    network = ref.LoRANetwork(ref_unet, rank=4, alpha=1.0)
    opt = torch.optim.AdamW(network.parameters(), lr=HP["lr"])
    enc = {p: bb.encode([p]).tokens for p in ("", "van gogh", "a painting")}
    pairs = [(enc["van gogh"], enc["van gogh"], enc[""], enc["a painting"])]
    ref.train(ref_unet, network, ref.create_noise_scheduler(), opt, pairs, HP["iterations"], HP["max_denoising_steps"],
              torch.Generator().manual_seed(0), HP["resolution"], batch_size=2)

    spec = RunSpec(method="leco", backbone=BackboneRef(id="t", path="."), erase=["van gogh"], anchor="a painting",
                   seed=0, device="cpu", out_dir=".")
    torch.manual_seed(0)
    out = leco.run(bb, spec, leco.HParams(**HP), LOG)
    assert out["edited"] and out["metrics"]["n_target_modules"] == len(network.unet_loras)

    x, t, c = torch.randn(1, 4, 8, 8), torch.tensor(500), enc["a painting"]
    with torch.no_grad():
        base = ref_unet(x, t, encoder_hidden_states=c).sample  # multiplier 0 outside ``with network``
        with network:
            want = ref_unet(x, t, encoder_hidden_states=c).sample
        got = bb.unet(x, t, encoder_hidden_states=c).sample
    assert (want - base).abs().max() > 1e-3
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("model", ["sd", "sdxl"])
def test_run_and_reload(model, tiny_dir, tiny_sdxl_dir, tmp_path) -> None:
    path, ref_id = (tiny_dir, "tiny-sd") if model == "sd" else (tiny_sdxl_dir, "tiny-sdxl")
    bref = BackboneRef(id=ref_id, path=path, dtype="float32")
    spec = RunSpec(method="leco", backbone=bref, erase=["van gogh painting"], anchor="a painting",
                   hparams=HP, seed=0, device="cpu", out_dir=tmp_path / "out")
    args = (["van gogh painting of a church"], [0])
    bb = load_backbone(bref, device="cpu")
    before = np.asarray(bb.sample(*args, steps=2, size=64)[0]).astype(int)
    run_method(spec)
    attach_saved_artifact(bb, tmp_path / "out")
    edited = np.asarray(bb.sample(*args, steps=2, size=64)[0])
    assert np.abs(edited.astype(int) - before).max() > 0
    again = load_backbone(bref, device="cpu")
    attach_saved_artifact(again, tmp_path / "out")
    np.testing.assert_array_equal(np.asarray(again.sample(*args, steps=2, size=64)[0]), edited)
