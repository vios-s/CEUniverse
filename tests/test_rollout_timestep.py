# MIT License — Copyright (c) 2026 CEUniverse authors
"""The timestep told to the UNet must match the noise left in the partially denoised latent."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
from diffusers import UNet2DConditionModel

from ceu.backbones.tiny import save_tiny_sd
from ceu.registry import get_method_module
from ceu.runner import run as run_spec
from ceu.spec import RunSpec

N = 10
STRIDE = 1000 // N
CASES: dict[str, dict] = {
    "ace": {"iterations": 12},
    "aegis": {"iterations": 12, "warmup_iter": 0, "attack_steps": 2},
    "age": {"iterations": 12, "pgd_num_steps": 1, "max_vocab_scan": 20},
    "ant": {"iterations": 8, "before_step": 4},
    "care": {"iterations": 12, "iti_rounds": 1, "ti_steps": 1, "initializer_prompt": "x"},
    "eap": {"iterations": 12, "pgd_num_steps": 1, "max_vocab_scan": 20},
    "race": {"iterations": 12, "pgd_steps": 1},
    "receler": {"iterations": 12, "advrs_iters": 1},
    "tokenerase": {"iterations": 12, "text_train_steps": 6, "num_ref_images": 2, "initializer_token": "x"},
}


@pytest.mark.parametrize("method", CASES)
def test_training_timestep_matches_latent_noise(method: str, tmp_path: Path, monkeypatch) -> None:
    calls: list[int] = []
    orig = UNet2DConditionModel.forward

    def spy(self, sample, timestep, *args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(int(torch.as_tensor(timestep).flatten()[0]))
        return orig(self, sample, timestep, *args, **kwargs)

    monkeypatch.setattr(UNet2DConditionModel, "forward", spy)
    mod = get_method_module(method)
    spec = {
        "method": method,
        "backbone": {"id": "tiny", "path": str(save_tiny_sd(tmp_path / "sd"))},
        "erase": ["cat"],
        "seed": 3,
        "device": "cpu",
        "out_dir": str(tmp_path / "out"),
        "hparams": {"ddim_steps": N, **CASES[method]},
    }
    if mod.CAPS.get("anchor"):
        spec["anchor"] = "dog"
    if mod.CAPS.get("preserve"):
        spec["preserve"] = ["tree", "car"]
    run_spec(RunSpec.model_validate(spec))

    # A rollout is a run top, top - STRIDE, ...; the first other call after it is the training step.
    # ANT does two rollouts before its training calls, so every pending latent is compared.
    top = 1 + STRIDE * (N - 1)
    checked, i = 0, 0
    pending: list[int] = []
    while i < len(calls):
        if calls[i] == top:
            last = calls[i]
            i += 1
            while i < len(calls) and calls[i] == last - STRIDE:
                last = calls[i]
                i += 1
            pending.append(last - STRIDE)
            continue
        if pending:
            gap = abs(calls[i] - pending[0])
            assert gap <= 3 * STRIDE, f"UNet told t={calls[i]}, latent is at t~{pending[0]}"
            checked += 1
            pending = []
        i += 1
    assert checked >= 4
