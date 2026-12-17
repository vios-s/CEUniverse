# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests of Mosaic against the authors' mask and sampling loop (tests/reference/mosaic_reference.py)."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from safetensors.torch import save_file

from ceu.eval.generate import load_eval_backbone
from ceu.methods import mosaic
from ceu.methods.eraseanything import lora_config
from ceu.runner import run as run_spec
from ceu.spec import RunSpec
from peft import get_peft_model, set_peft_model_state_dict
from reference import mosaic_reference as ref

NAMES = [f"transformer_blocks.0.attn.{p}" for p in ("add_k_proj", "add_q_proj")]


def _spec(tiny_flux_dir: Path, out: Path, **hparams) -> RunSpec:
    return RunSpec.model_validate(
        {
            "method": "mosaic",
            "backbone": {"id": "tiny-flux", "path": str(tiny_flux_dir), "dtype": "float32"},
            "erase": ["an image of a cat", "an image of a dog"], "anchor": ["an image", "a picture"],
            "preserve": ["tree", "car", "sky"], "seed": 7, "device": "cpu", "out_dir": str(out), "hparams": hparams,
        }
    )


def test_blend_matches_the_authors_mask() -> None:
    torch.manual_seed(0)
    v_base = torch.randn(1, 64, 8)
    v_loras = v_base + torch.randn(3, 1, 64, 8) * torch.rand(3, 1, 64, 1) ** 4
    got = mosaic.blend(v_base, v_loras, 0.5, 0.1, 0.9)
    assert torch.allclose(got, ref.compose(v_base, list(v_loras)), atol=1e-6)
    replaced = (got != v_base).any(-1).sum()
    assert 0 < replaced < 64


def test_saved_run_samples_like_the_authors_loop(tiny_flux_dir: Path, tmp_path: Path) -> None:
    torch.manual_seed(1)
    paths, states = [], []
    for i in range(2):
        state = {}
        for n in NAMES:
            state |= {f"{n}.lora_A.weight": torch.randn(2, 32), f"{n}.lora_B.weight": torch.randn(32, 2)}
        states.append(state)
        paths.append(tmp_path / f"{i}.safetensors")
        save_file({f"transformer.{k}": v for k, v in state.items()}, paths[-1])
    out = tmp_path / "run"
    run_spec(_spec(tiny_flux_dir, out, lora_paths=[str(p) for p in paths]))
    bb = load_eval_backbone(tiny_flux_dir, delta_dir=out, dtype="float32", device="cpu")

    base = load_eval_backbone(tiny_flux_dir, dtype="float32", device="cpu")
    models = [base.transformer]
    for state in states:
        m = get_peft_model(copy.deepcopy(base.transformer), lora_config(state))
        set_peft_model_state_dict(m, {f"base_model.model.{k}": v for k, v in state.items()})
        models.append(m)
    cond = base.encode(["a cat and a dog"])
    shape, cond.extras["img_ids"] = base.default_packed_latent_shape(1)

    def field(model):
        def f(x, t):
            base.transformer = model
            return base.predict(x, t, cond, guidance=3.5)
        return f

    noise = torch.randn(shape, generator=torch.Generator().manual_seed(5))
    sched = FlowMatchEulerDiscreteScheduler.from_config(base.scheduler.config)
    with torch.no_grad():
        for _ in range(2):  # the second trajectory checks that the step counter restarts
            sched.set_timesteps(sigmas=torch.linspace(1, 1 / 28, 28).tolist())
            want = ref.run_mosaic(field(models[0]), [field(m) for m in models[1:]], noise, sched)
            got = bb.denoise_to(28, cond, seed=5, n_steps=28)
            assert torch.allclose(got, want, atol=1e-4)
        sched.set_timesteps(sigmas=torch.linspace(1, 1 / 28, 28).tolist())
        plain = ref.run_mosaic(field(models[0]), [], noise, sched, 0, -1)
    assert (want - plain).abs().max() > 1e-2
    assert len(bb.sample(["a cat"], [0], steps=3, size=16)) == 1


def test_runner_trains_one_lora_per_concept(tiny_flux_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    done = run_spec(_spec(tiny_flux_dir, out, iterations=2, num_images=1, keywords=["cat", "dog"]))
    assert {"concept0_loss_esd", "concept1_loss_nce"} <= set(done.metrics)
    assert not (out / "edited.safetensors").exists()  # nothing is merged: the artifact acts while sampling
    load_eval_backbone(tiny_flux_dir, delta_dir=out, dtype="float32", device="cpu")

    one = _spec(tiny_flux_dir, tmp_path / "one")
    one.erase, one.anchor = one.erase[:1], ""
    with pytest.raises(ValueError, match="at least two"):
        run_spec(one)
