# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for Concept Steerers: k-SAE top-k sparsity & parity, runtime hook, and Runner export."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.methods import concept_steerers
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.concept_steerers_reference import reference_topk_sae_forward


def test_concept_steerers_ksae_parity_and_loss() -> None:
    torch.manual_seed(7)
    d_model = 16
    sae = concept_steerers.KSparseAutoencoder(d_model=d_model, expansion_factor=4, k_sparse=6)
    x = torch.randn(10, d_model)

    recons_c, z_c = sae(x)
    recons_r, z_r = reference_topk_sae_forward(
        x,
        sae.pre_bias,
        sae.encoder.weight,
        sae.latent_bias,
        sae.decoder.weight,
        k_sparse=6,
    )
    assert torch.allclose(recons_c, recons_r, atol=1e-6)
    assert torch.allclose(z_c, z_r, atol=1e-6)
    assert int((z_c > 0).sum(dim=-1).max().item()) <= 6

    loss_c = concept_steerers.compute_sae_reconstruction_loss(x, recons_c)
    loss_r = torch.nn.functional.mse_loss(recons_r, x)
    assert torch.allclose(loss_c, loss_r, atol=1e-6)
    loss_c.backward()
    assert sae.encoder.weight.grad is not None and torch.isfinite(sae.encoder.weight.grad).all()


def test_concept_steerers_runtime_hook_and_runner(
    fresh_tiny_bb,
    tiny_dir: Path,
    tmp_path: Path,
) -> None:
    bb = fresh_tiny_bb
    before_tok = bb.encode(["cat"], grad=False).tokens.detach().clone()

    hp = concept_steerers.HParams(
        expansion_factor=4,
        k_sparse=8,
        steer_top_k=4,
        steer_lambda=1.5,
        train_steps=15,
    )
    spec_mem = RunSpec.model_validate(
        {
            "method": "concept_steerers",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "anchor": ["dog"],
            "seed": 51,
            "device": "cpu",
            "out_dir": str(tmp_path / "mem"),
        }
    )
    import logging

    res = concept_steerers.run(bb, spec_mem, hp, logging.getLogger("test_cs"))
    assert res["metrics"]["max_frozen_abs_diff"] == 0.0
    assert res["metrics"]["steering_delta_norm"] > 0.0

    steered_tok = bb.encode(["cat"], grad=False).tokens.detach().clone()
    # BOS token stays untouched; non-BOS tokens are shifted by runtime hook
    assert torch.allclose(steered_tok[:, 0, :], before_tok[:, 0, :], atol=1e-6)
    assert not torch.allclose(steered_tok[:, 1:, :], before_tok[:, 1:, :], atol=1e-5)

    # Removing hook restores exact original CLIP encodings
    assert concept_steerers.remove_steering_hooks(bb) == 1
    restored_tok = bb.encode(["cat"], grad=False).tokens.detach().clone()
    assert torch.allclose(restored_tok, before_tok, atol=1e-6)

    # Full Runner export test
    out_dir = tmp_path / "run_concept_steerers"
    spec = RunSpec.model_validate(
        {
            "method": "concept_steerers",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "anchor": ["dog"],
            "seed": 51,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {"expansion_factor": 4, "k_sparse": 8, "train_steps": 15},
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "hook_config.json").is_file()
    assert (out_dir / "hook_tensors.safetensors").is_file()
    assert not (out_dir / "edited.safetensors").exists()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_hook_layers"] == 1
