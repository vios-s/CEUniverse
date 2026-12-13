# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for Semantic Surgery: gate/edit parity, reversible text hook, and Runner export."""
from __future__ import annotations

import logging
from pathlib import Path

import torch

from ceu.methods import semantic_surgery
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.semantic_surgery_reference import reference_semantic_surgery_edit


def test_semantic_surgery_gate_and_edit_parity() -> None:
    torch.manual_seed(9)
    hidden = torch.randn(3, 8, 16)
    d_concepts = torch.randn(2, 8, 16)
    u_concepts = torch.randn(2, 16)
    eos_idx = torch.tensor([3, 5, 7], dtype=torch.long)

    # Align batch element 0 strongly with concept 0, make element 2 orthogonal
    hidden[0, 3, :] = u_concepts[0] * 3.0
    edited_c, alpha_c = semantic_surgery.compute_semantic_surgery_edit(
        hidden,
        d_concepts,
        u_concepts,
        eos_indices=eos_idx,
        beta=-0.2,
        gamma=0.05,
        alpha_threshold=0.3,
        lambda_weight=1.0,
    )
    edited_r, alpha_r = reference_semantic_surgery_edit(
        hidden,
        d_concepts,
        u_concepts,
        eos_indices=eos_idx,
        beta=-0.2,
        gamma=0.05,
        alpha_threshold=0.3,
        lambda_weight=1.0,
    )
    assert torch.allclose(edited_c, edited_r, atol=1e-6)
    assert torch.allclose(alpha_c, alpha_r, atol=1e-6)
    assert alpha_c[0, 0] > 0.9


def test_semantic_surgery_hook_and_runner(
    fresh_tiny_bb,
    tiny_dir: Path,
    tmp_path: Path,
) -> None:
    bb = fresh_tiny_bb
    before = bb.encode(["cat"], grad=False).tokens.detach().clone()

    # Low threshold/bias so concept direction triggers cleanly even on random tiny CLIP
    hp = semantic_surgery.HParams(beta=0.5, gamma=0.1, alpha_threshold=0.0, lambda_weight=1.0)
    spec_mem = RunSpec.model_validate(
        {
            "method": "semantic_surgery",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "anchor": "dog",
            "seed": 23,
            "device": "cpu",
            "out_dir": str(tmp_path / "mem"),
        }
    )
    res = semantic_surgery.run(bb, spec_mem, hp, logging.getLogger("test_ss"))
    assert res["metrics"]["max_frozen_abs_diff"] == 0.0

    steered = bb.encode(["cat"], grad=False).tokens.detach().clone()
    assert not torch.allclose(steered, before, atol=1e-6)

    assert semantic_surgery.remove_semantic_surgery_hooks(bb) == 1
    restored = bb.encode(["cat"], grad=False).tokens.detach().clone()
    assert torch.allclose(restored, before, atol=1e-6)

    out_dir = tmp_path / "run_semantic_surgery"
    spec = RunSpec.model_validate(
        {
            "method": "semantic_surgery",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat", "dog"],
            "anchor": "",
            "seed": 23,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {"beta": -0.35, "gamma": 0.05, "alpha_threshold": 0.3},
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "hook_config.json").is_file()
    assert (out_dir / "hook_tensors.safetensors").is_file()
    assert not (out_dir / "edited.safetensors").exists()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
