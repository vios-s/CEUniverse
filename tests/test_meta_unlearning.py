# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for Meta-Unlearning: gradient accumulation and Runner delta export."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.backbones.base import load_backbone
from ceu.methods import meta_unlearning
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec


def test_denoise_grads_do_not_depend_on_micro_batch(tiny_dir: Path) -> None:
    bb = load_backbone(BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32"), device="cpu")
    params = list(bb.unet.parameters())
    hw = bb.unet.config.sample_size
    x = torch.randn(3, bb.unet.config.in_channels, hw, hw)
    tokens = bb.encode(["a", "b", "c"]).tokens
    out = []
    for micro, coef in ((3, 1.0), (2, -0.5)):
        torch.manual_seed(0)
        acc = [torch.zeros_like(p) for p in params]
        meta_unlearning.add_denoise_grads(bb, bb.unet, params, x, tokens, acc, coef, micro)
        out.append(torch.cat([g.flatten() for g in acc]))
    assert out[0].abs().sum() > 0
    assert torch.allclose(out[0], -2.0 * out[1], atol=1e-5)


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
            "hparams": {"steps": 4, "lr": 1e-3, "inner_lr": 1e-3, "pool_size": 3, "batch_size": 2, "ddim_steps": 4},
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
