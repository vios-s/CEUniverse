# MIT License — Copyright (c) 2026 CEUniverse authors
"""Offline CPU unit and gradient-parity tests for shared Wave-2 ops and ESD-x / ESD-u."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
import torch

from ceu.backbones.base import load_backbone
from ceu.backbones.tiny import make_tiny_sd
from ceu.methods import esd
from ceu.ops.params import (
    NOXATTN_EXCLUDED_PREFIXES,
    clone_frozen_unet,
    configure_trainable_params,
    select_parameters,
    snapshot_parameters_cpu,
)
from ceu.ops.targets import make_esd_ddim_scheduler
from ceu.registry import load_registry
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, RunSpec
from reference.esd_reference import (
    ref_esd_step_loss_and_grads,
    ref_esd_train_steps,
    ref_is_trainable,
)


def _rel_grad_error(g_a: torch.Tensor, g_b: torch.Tensor) -> float:
    denom = max(float(g_b.norm().item()), 1e-12)
    return float((g_a - g_b).norm().item()) / denom


def test_wave2_parameter_selectors_and_freeze(tiny_bb: Any) -> None:
    all_keys = set(select_parameters(tiny_bb, "full").keys())
    xattn_keys = set(select_parameters(tiny_bb, "xattn").keys())
    noxattn_keys = set(select_parameters(tiny_bb, "noxattn").keys())
    non_text_keys = set(select_parameters(tiny_bb, "non_text").keys())
    notime_keys = set(select_parameters(tiny_bb, "notime").keys())
    selfattn_keys = set(select_parameters(tiny_bb, "selfattn").keys())
    trce2_keys = set(select_parameters(tiny_bb, "trce_stage2").keys())
    text_kv_keys = set(select_parameters(tiny_bb, "text_kv").keys())

    assert xattn_keys == {f"unet.{n}" for n, _ in tiny_bb.unet.named_parameters() if ref_is_trainable(n, "esd-x")}
    assert noxattn_keys == {f"unet.{n}" for n, _ in tiny_bb.unet.named_parameters() if ref_is_trainable(n, "esd-u")}
    assert all(not k.startswith(NOXATTN_EXCLUDED_PREFIXES) for k in noxattn_keys)
    assert xattn_keys.isdisjoint(noxattn_keys)
    assert non_text_keys >= noxattn_keys
    assert notime_keys == (xattn_keys | noxattn_keys)
    assert selfattn_keys < noxattn_keys
    assert trce2_keys > selfattn_keys
    assert text_kv_keys < xattn_keys
    assert len(all_keys) == len(xattn_keys) + len(non_text_keys)

    names, params = configure_trainable_params(tiny_bb, "noxattn")
    assert set(names) == noxattn_keys and len(params) == len(noxattn_keys)
    for mod in tiny_bb.text_encoders():
        assert all(not p.requires_grad for p in mod.parameters())
    assert all(not p.requires_grad for p in tiny_bb.vae.parameters())
    for name, p in tiny_bb.parameters("all").items():
        assert p.requires_grad == (name in noxattn_keys)

    teacher = clone_frozen_unet(tiny_bb)
    assert not teacher.training
    assert all(not p.requires_grad for p in teacher.parameters())


@pytest.mark.parametrize("variant", ["esd-x", "esd-u"])
def test_esd_single_step_loss_and_gradient_parity_tiny(tiny_dir: Path, variant: str) -> None:
    bb = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    sched = make_esd_ddim_scheduler(bb.scheduler.config, sampling_steps=10, device="cpu")
    uncond_tok = bb.encode([""], grad=False).tokens
    erase_tok = bb.encode(["a photo of a cat"], grad=False).tokens
    z_T_raw = torch.randn((1, 4, 8, 8), generator=torch.Generator("cpu").manual_seed(17))
    stop_idx = 4

    teacher = clone_frozen_unet(bb)
    selector = "xattn" if variant == "esd-x" else "noxattn"
    selected_keys, params = configure_trainable_params(bb, selector)
    loss_ours, _ = esd.esd_train_step(
        bb.unet,
        teacher,
        sched,
        uncond_tokens=uncond_tok,
        erase_token=erase_tok,
        anchor_token=uncond_tok,
        latents_z_T=z_T_raw * sched.init_noise_sigma,
        stop_index=stop_idx,
        start_guidance=3.0,
        negative_guidance=1.5,
    )
    loss_ours.backward()
    ours_grads = {k: p.grad.detach().cpu() for k, p in zip(selected_keys, params)}

    loss_ref, ref_grads = ref_esd_step_loss_and_grads(
        bb.unet,
        bb.scheduler.config,
        uncond_emb=uncond_tok,
        erase_emb=erase_tok,
        anchor_emb=uncond_tok,
        z_T_raw=z_T_raw,
        stop_index=stop_idx,
        variant=variant,
        sampling_steps=10,
        start_guidance=3.0,
        eta=1.5,
    )

    assert set(ours_grads.keys()) == set(ref_grads.keys())
    assert abs(float(loss_ours.item()) - loss_ref) <= 1e-6
    max_rel = max(_rel_grad_error(ours_grads[k], ref_grads[k]) for k in ours_grads)
    assert max_rel <= 1e-5, f"{variant} max_rel gradient diff = {max_rel:.3e}"


@pytest.mark.parametrize("variant", ["esd-x", "esd-u"])
def test_esd_multi_step_weight_parity_and_frozen_invariant(tiny_dir: Path, tmp_path: Path, variant: str) -> None:
    bb_a = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    before = snapshot_parameters_cpu(bb_a)
    # Encoded in one batch, as esd.run does: another batch size rounds differently, and Adam amplifies that.
    uncond_tok, erase_tok = bb_a.encode(["", "van gogh"], grad=False).tokens.split(1)

    gen = torch.Generator("cpu").manual_seed(99)
    raw_schedule = [(s, torch.randn((1, 4, 8, 8), generator=gen)) for s in (1, 5, 2)]
    run_schedule = [(s, z, 0) for s, z in raw_schedule]

    spec = RunSpec(
        method="esd",
        backbone=BackboneRef(id="tiny", path=tiny_dir, dtype="float32"),
        erase=["van gogh"],
        anchor="",
        hparams={
            "variant": variant,
            "iterations": 3,
            "lr": 1e-3,
            "negative_guidance": 1.0,
            "start_guidance": 3.0,
            "sampling_steps": 10,
        },
        seed=0,
        device="cpu",
        out_dir=tmp_path / f"out_{variant}",
    )
    hp = esd.HParams(**spec.hparams)
    res = esd.run(
        bb_a,
        spec,
        hp,
        logging.getLogger(f"test.{variant}"),
        step_schedule=run_schedule,
    )

    bb_ref = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    ref_weights, _ = ref_esd_train_steps(
        bb_ref.unet,
        bb_ref.scheduler.config,
        uncond_emb=uncond_tok,
        erase_emb=erase_tok,
        anchor_emb=uncond_tok,
        step_schedule=raw_schedule,
        variant=variant,
        lr=1e-3,
        sampling_steps=10,
        start_guidance=3.0,
        eta=1.0,
    )

    edited_set = set(res["edited"])
    assert res["metrics"]["max_frozen_abs_diff"] == 0.0
    assert res["metrics"]["n_changed"] == len(edited_set)
    err = update = 0.0
    for name, param in bb_a.parameters("all").items():
        cur = param.detach().cpu()
        if name in edited_set:
            err += float((cur - ref_weights[name]).double().square().sum())
            update += float((ref_weights[name] - before[name]).double().square().sum())
        else:
            assert torch.equal(cur, before[name]), f"frozen param changed: {name}"
    # Relative to the whole update: Adam turns rounding in a few near-zero gradients, which depends on the CPU, into visible steps.
    assert err**0.5 < 1e-3 * update**0.5


def test_esd_runner_presets_ddpm_bin_and_custom_anchor(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "esd_run"
    spec = RunSpec(
        method="esd",
        backbone=BackboneRef(id="tiny", path=tiny_dir, dtype="float32"),
        erase=["a cat", "a dog"],
        anchor="an object",
        preset="esd_u_1",
        hparams={"iterations": 2, "sampling_steps": 6, "timestep_mode": "ddpm_bin", "lr": 1e-4},
        seed=7,
        device="cpu",
        out_dir=out_dir,
    )
    done = run_spec(spec)
    assert done.status == "ok"
    assert (out_dir / "DONE.json").is_file()
    assert (out_dir / "edited.safetensors").is_file()
    assert done.metrics["variant"] == "esd-u"
    assert done.metrics["n_steps"] == 2
    assert done.metrics["max_frozen_abs_diff"] == 0.0

    # Verify delta round-trip reproduces modified backbone outputs identically.
    bb_live = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    bb_live.load_delta(out_dir, strict_base=True)
    x = torch.randn((1, 4, 8, 8), generator=torch.Generator("cpu").manual_seed(3))
    t = torch.tensor([120], dtype=torch.long)
    cond = bb_live.encode(["a cat"])
    with torch.no_grad():
        pred_loaded = bb_live.predict(x, t, cond)

    bb_base = make_tiny_sd(tmp_path / "tiny_check", seed=0)
    with torch.no_grad():
        pred_base = bb_base.predict(x, t, cond)
    assert float((pred_loaded - pred_base).abs().max().item()) > 0.0

    # Verify registry exposes esd with presets cleanly.
    reg = load_registry("methods")
    assert "esd" in reg and reg["esd"].family == "finetune"
    assert {"esd_x_1", "esd_x_3", "esd_u_1", "esd_u_3", "reference_esd_x_200", "reference_esd_u_200"} <= set(
        reg["esd"].presets
    )
