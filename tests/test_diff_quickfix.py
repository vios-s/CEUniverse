# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for Diff-QuickFix: bias-aware float64 solver parity and Runner text_encoder delta."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.methods import diff_quickfix
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.diff_quickfix_reference import reference_diff_quickfix_solve


def test_diff_quickfix_solver_parity_with_bias() -> None:
    torch.manual_seed(0)
    proj = torch.nn.Linear(16, 16, bias=True)
    contexts = [torch.randn(5, 16), torch.randn(4, 16)]
    targets = [torch.randn(5, 16), torch.randn(4, 16)]

    w_ceu = diff_quickfix.solve_diff_quickfix_proj(proj, contexts, targets, lamb=0.01)
    w_ref = reference_diff_quickfix_solve(proj, contexts, targets, lamb=0.01)
    assert torch.allclose(w_ceu, w_ref, atol=1e-7)


def test_diff_quickfix_runner_delta_and_zero_unet_diff(
    fresh_tiny_bb,
    tiny_dir: Path,
    tmp_path: Path,
) -> None:
    unet_before = {k: p.detach().clone() for k, p in fresh_tiny_bb.unet.named_parameters()}
    out_dir = tmp_path / "run_dqf"
    spec = RunSpec.model_validate(
        {
            "method": "diff_quickfix",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "anchor": "dog",
            "seed": 73,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {"self_layer": 0, "lamb": 0.01},
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "edited.safetensors").is_file()
    assert done.metrics["n_pairs"] == 4
    # Reload delta onto a fresh backbone and confirm UNet stays 100% untouched
    fresh_tiny_bb.load_delta(out_dir, strict_base=True)
    for k, p in fresh_tiny_bb.unet.named_parameters():
        assert torch.equal(p, unet_before[k])
