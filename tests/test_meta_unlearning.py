# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for Meta-Unlearning: meta-gradient combination parity and Runner delta export."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.backbones.base import load_backbone
from ceu.methods import meta_unlearning
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec
from reference.meta_unlearning_reference import reference_combine_meta_gradients


def test_meta_unlearning_gradient_combination_parity() -> None:
    torch.manual_seed(41)
    shapes = [(4, 8), (8,)]
    gu = [torch.randn(s) for s in shapes]
    g1i = [torch.randn(s) for s in shapes]
    g1t = [torch.randn(s) for s in shapes]
    g2h = [torch.randn(s) for s in shapes]
    g2t = [torch.randn(s) for s in shapes]
    g2i = [torch.randn(s) for s in shapes]

    out_c = meta_unlearning.combine_meta_gradients(
        gu, g1i, g1t, g2h, g2t, g2i,
        gamma1_irt=0.1, gamma1_tgt=0.2, gamma2_hrm=0.15, gamma2_tgt=0.05, gamma2_irt=0.08,
    )
    out_r = reference_combine_meta_gradients(
        gu, g1i, g1t, g2h, g2t, g2i,
        gamma1_irt=0.1, gamma1_tgt=0.2, gamma2_hrm=0.15, gamma2_tgt=0.05, gamma2_irt=0.08,
    )
    for gc, gr in zip(out_c, out_r):
        assert torch.allclose(gc, gr, atol=1e-7)


def test_meta_unlearning_runner_and_delta(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_meta_unlearning"
    spec = RunSpec.model_validate(
        {
            "method": "meta_unlearning",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "anchor": "dog",
            "preserve": ["a scenic mountain"],
            "seed": 44,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {"steps": 4, "lr": 1e-3, "inner_lr": 1e-3, "pool_size": 1, "ddim_steps": 4},
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "edited.safetensors").is_file()
    assert done.metrics["n_edited_params"] > 0

    base_bb = load_backbone(BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32"), device="cpu")
    before = {k: p.clone() for k, p in base_bb.parameters("text_attn").items()}
    base_bb.load_delta(out_dir, strict_base=True)
    after = base_bb.parameters("text_attn")
    assert any(not torch.allclose(before[k], after[k], atol=1e-7) for k in before)
