# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for SAFREE: orthogonal subspace projection parity, FFT, and hook_config Runner."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.methods import safree
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.safree_reference import reference_safree_project


def test_safree_projection_and_fft_parity(fresh_tiny_bb) -> None:
    bb = fresh_tiny_bb
    u_c, p_c = safree.build_toxic_subspace(bb, ["cat", "naked person"])
    assert p_c.shape == (u_c.shape[0], u_c.shape[0])

    # Craft tokens with direct alignment to toxic subspace
    toks = bb.encode(["cat"]).tokens
    proj_c, trig_c, svf = safree.safree_project_embeddings(toks, p_c, alpha=0.01)
    proj_r, trig_r = reference_safree_project(toks, p_c, alpha=0.01)
    assert trig_c is True and trig_r is True and svf > 0
    assert torch.allclose(proj_c, proj_r, atol=1e-6)
    # Orthogonal component in P_C must vanish on projected risky tokens
    assert float(((proj_c[0, 1:] @ p_c) ** 2).sum().item()) < 1e-6

    fft_out = safree.safree_fft_reattention(torch.randn(1, 16, 8), alpha_fft=0.5)
    assert fft_out.shape == (1, 16, 8) and torch.isfinite(fft_out).all()


def test_safree_runner_writes_hook_config_and_zero_weight_diff(
    tiny_dir: Path, tmp_path: Path
) -> None:
    out_dir = tmp_path / "run_safree"
    spec = RunSpec.model_validate(
        {
            "method": "safree",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "seed": 43,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {"alpha": 0.01, "enable_fft_reattn": True},
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "hook_config.json").is_file()
    assert (out_dir / "hook_tensors.safetensors").is_file()
    assert not (out_dir / "edited.safetensors").exists()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_hook_layers"] > 0
