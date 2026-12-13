# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for MCE: Hard-Concrete mask bounds, global binarization parity, Runner."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.methods import mce
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.mce_reference import reference_binarize_global


def test_mce_hard_concrete_and_binarization_parity() -> None:
    torch.manual_seed(0)
    logits = torch.tensor([3.0, 0.5, -1.0, 2.0], requires_grad=True)
    m = mce.hard_concrete_mask(logits, generator=torch.Generator().manual_seed(7))
    assert (m >= 0.0).all() and (m <= 1.0).all()
    m.sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    lambs = [torch.tensor([5.0, 1.0, 4.0]), torch.tensor([2.0, 6.0])]
    b_c = mce.binarize_masks(lambs, scope="global", keep_ratio=0.6)
    b_r = reference_binarize_global(lambs, keep_ratio=0.6)
    for mc, mr in zip(b_c, b_r):
        assert torch.equal(mc, mr)
    assert int(sum(int(x.sum().item()) for x in b_c)) == 3


def test_mce_runner_writes_hook_masks_and_zero_weight_diff(
    tiny_dir: Path, tmp_path: Path
) -> None:
    out_dir = tmp_path / "run_mce"
    spec = RunSpec.model_validate(
        {
            "method": "mce",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "preserve": ["dog", "tree"],
            "seed": 47,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {
                "steps": 3,
                "ddim_steps": 4,
                "binarize": True,
                "keep_ratio": 0.9,
            },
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
