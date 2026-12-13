# MIT License — Copyright (c) 2026 CEUniverse authors
"""Offline CPU unit, saliency-mask, and gradient-parity tests for SalUn."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
import torch
from diffusers import DDPMScheduler
from PIL import Image

from ceu.backbones.base import load_backbone
from ceu.methods import esd, salun
from ceu.ops.params import configure_trainable_params, select_parameters, snapshot_parameters_cpu
from ceu.ops.saliency import (
    apply_gradient_mask,
    compute_unet_saliency_mask,
    threshold_saliency_gradients,
)
from ceu.ops.targets import make_esd_ddim_scheduler
from ceu.registry import load_registry
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, RunSpec
from reference.salun_reference import (
    ref_compute_saliency_mask,
    ref_esd_masked_step_loss_and_grads,
    ref_random_label_step_loss_and_grads,
    ref_random_label_train_steps,
)


def _rel_grad_error(g_a: torch.Tensor, g_b: torch.Tensor) -> float:
    denom = max(float(g_b.norm().item()), 1e-12)
    return float((g_a - g_b).norm().item()) / denom


def _make_random_rl_schedule(
    bb: Any,
    *,
    n_steps: int,
    batch_size: int = 2,
    seed: int = 123,
) -> list[tuple[torch.Tensor, ...]]:
    gen = torch.Generator("cpu").manual_seed(seed)
    f_emb = bb.encode(["a photo of a nude person"] * batch_size, grad=False).tokens
    p_emb = bb.encode(["a photo of a person wearing clothes"] * batch_size, grad=False).tokens
    r_emb = bb.encode(["a photo of a person wearing clothes"] * batch_size, grad=False).tokens
    shape = (batch_size, 4, 8, 8)
    out: list[tuple[torch.Tensor, ...]] = []
    for _ in range(n_steps):
        f_lat = torch.randn(shape, generator=gen, dtype=torch.float32)
        p_lat = f_lat.clone()
        r_lat = torch.randn(shape, generator=gen, dtype=torch.float32)
        t_f = torch.randint(0, 1000, (batch_size,), generator=gen, dtype=torch.long)
        n_f = torch.randn(shape, generator=gen, dtype=torch.float32)
        t_r = torch.randint(0, 1000, (batch_size,), generator=gen, dtype=torch.long)
        n_r = torch.randn(shape, generator=gen, dtype=torch.float32)
        out.append((f_lat, p_lat, f_emb, p_emb, t_f, n_f, r_lat, r_emb, t_r, n_r))
    return out


@pytest.mark.parametrize("threshold", [0.0, 0.25, 0.5, 1.0])
@pytest.mark.parametrize("per_sample_timestep", [True, False])
def test_saliency_mask_bit_parity_tiny(
    tiny_dir: Path, threshold: float, per_sample_timestep: bool
) -> None:
    bb = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    sched = DDPMScheduler.from_config(bb.scheduler.config)
    uncond_tok = bb.encode([""], grad=False).tokens
    cond_tok = bb.encode(["a photo of a dog"] * 2, grad=False).tokens

    gen = torch.Generator("cpu").manual_seed(77)
    lats = [torch.randn((2, 4, 8, 8), generator=gen), torch.randn((2, 4, 8, 8), generator=gen)]
    conds = [cond_tok, cond_tok]

    t_shape = (2,) if per_sample_timestep else (1,)
    schedule = [
        (
            torch.randint(0, 1000, t_shape, generator=gen, dtype=torch.long),
            torch.randn((2, 4, 8, 8), generator=gen),
        )
        for _ in range(2)
    ]

    mask_ours, stats = compute_unet_saliency_mask(
        bb,
        sched,
        forget_latents=lats,
        forget_conds=conds,
        uncond_tokens=uncond_tok,
        guidance_scale=7.5,
        threshold=threshold,
        per_sample_timestep=per_sample_timestep,
        batch_schedule=schedule,
    )
    ref_batches = [(z, c, t, n) for z, c, (t, n) in zip(lats, conds, schedule)]
    mask_ref = ref_compute_saliency_mask(
        bb.unet,
        bb.scheduler.config,
        batches=ref_batches,
        uncond_emb=uncond_tok,
        guidance_scale=7.5,
        threshold=threshold,
    )

    assert set(mask_ours.keys()) == set(mask_ref.keys())
    for k in mask_ours:
        assert mask_ours[k].dtype == torch.bool
        assert torch.equal(mask_ours[k].to(torch.float32), mask_ref[k]), f"mask mismatch on {k}"
    assert stats["active_elements"] == int(stats["total_elements"] * threshold)

    with pytest.raises(ValueError):
        threshold_saliency_gradients({"a": torch.ones(2)}, threshold=1.5)


@pytest.mark.parametrize("selector", ["full", "xattn"])
def test_salun_random_label_step_loss_and_masked_grad_parity_tiny(
    tiny_dir: Path, selector: str
) -> None:
    bb = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    sched = DDPMScheduler.from_config(bb.scheduler.config)
    all_params = bb.parameters("all")
    gen = torch.Generator("cpu").manual_seed(11)
    grads_for_mask = {k: torch.randn(p.shape, generator=gen) for k, p in all_params.items()}
    mask = threshold_saliency_gradients(grads_for_mask, threshold=0.5)

    item = _make_random_rl_schedule(bb, n_steps=1, batch_size=2, seed=45)[0]
    f_lat, p_lat, f_emb, p_emb, t_f, n_f, r_lat, r_emb, t_r, n_r = item

    selected_keys, _ = configure_trainable_params(bb, selector)
    sel_map = {k: all_params[k] for k in selected_keys}
    bb.unet.zero_grad(set_to_none=True)
    loss_ours, stats = salun.salun_random_label_step(
        bb.unet,
        sched,
        forget_latents=f_lat,
        pseudo_latents=p_lat,
        forget_cond=f_emb,
        pseudo_cond=p_emb,
        t_forget=t_f,
        noise_forget=n_f,
        remain_latents=r_lat,
        remain_cond=r_emb,
        t_remain=t_r,
        noise_remain=n_r,
        alpha=0.5,
    )
    loss_ours.backward()
    apply_gradient_mask(sel_map, mask)
    ours_grads = {k: sel_map[k].grad.detach().cpu().clone() for k in selected_keys}

    loss_ref, ref_grads = ref_random_label_step_loss_and_grads(
        bb.unet,
        bb.scheduler.config,
        forget_latents=f_lat,
        pseudo_latents=p_lat,
        forget_emb=f_emb,
        pseudo_emb=p_emb,
        t_forget=t_f,
        noise_forget=n_f,
        remain_latents=r_lat,
        remain_emb=r_emb,
        t_remain=t_r,
        noise_remain=n_r,
        mask=mask,
        selector=selector,
        alpha=0.5,
    )

    assert set(ours_grads.keys()) == set(ref_grads.keys())
    assert abs(stats["loss_total"] - loss_ref) <= 1e-6
    for k in ours_grads:
        assert _rel_grad_error(ours_grads[k], ref_grads[k]) <= 1e-5
        inactive = mask[k] == 0.0
        if inactive.any():
            assert float(ours_grads[k][inactive].abs().max().item()) == 0.0


@pytest.mark.parametrize("selector", ["full", "xattn"])
def test_salun_multi_step_weight_parity_and_mask_invariance(
    tiny_dir: Path, tmp_path: Path, selector: str
) -> None:
    bb_a = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    before = snapshot_parameters_cpu(bb_a)
    all_params = bb_a.parameters("all")
    gen = torch.Generator("cpu").manual_seed(31)
    mask = threshold_saliency_gradients(
        {k: torch.randn(p.shape, generator=gen) for k, p in all_params.items()}, threshold=0.5
    )
    schedule = _make_random_rl_schedule(bb_a, n_steps=3, batch_size=2, seed=55)

    spec = RunSpec(
        method="salun",
        backbone=BackboneRef(id="tiny", path=tiny_dir, dtype="float32"),
        erase=["a photo of a nude person"],
        anchor="a photo of a person wearing clothes",
        preserve=["a photo of a person wearing clothes"],
        hparams={
            "objective": "random_label",
            "selector": selector,
            "mask_threshold": 0.5,
            "alpha": 0.5,
            "lr": 1e-3,
            "epochs": 1,
            "batch_size": 2,
        },
        seed=0,
        device="cpu",
        out_dir=tmp_path / f"salun_{selector}",
    )
    hp = salun.HParams(**spec.hparams)
    res = salun.run(
        bb_a,
        spec,
        hp,
        logging.getLogger(f"test.salun.{selector}"),
        mask_override=mask,
        random_label_schedule=schedule,
    )

    bb_ref = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    ref_weights, ref_losses = ref_random_label_train_steps(
        bb_ref.unet,
        bb_ref.scheduler.config,
        step_schedule=schedule,
        mask=mask,
        selector=selector,
        alpha=0.5,
        lr=1e-3,
    )

    assert res["metrics"]["max_frozen_abs_diff"] == 0.0
    assert res["metrics"]["max_masked_out_abs_diff"] == 0.0
    assert abs(res["metrics"]["loss_first"] - ref_losses[0]) <= 1e-6
    assert abs(res["metrics"]["loss_last"] - ref_losses[-1]) <= 1e-6

    edited_set = set(res["edited"])
    for name, param in bb_a.parameters("all").items():
        cur = param.detach().cpu()
        if name in edited_set:
            diff = float((cur - ref_weights[name]).abs().max().item())
            assert diff <= 1e-6, f"{selector} param {name} diff={diff:.3e}"
            inactive = mask[name] == 0.0
            if inactive.any():
                assert torch.equal(cur[inactive], before[name][inactive])
        else:
            assert torch.equal(cur, before[name])


def test_salun_esd_masked_step_parity_tiny(tiny_dir: Path) -> None:
    bb = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    uncond_tok = bb.encode([""], grad=False).tokens
    erase_tok = bb.encode(["church"], grad=False).tokens
    sched = make_esd_ddim_scheduler(bb.scheduler.config, sampling_steps=10, device="cpu")

    gen = torch.Generator("cpu").manual_seed(63)
    mask = threshold_saliency_gradients(
        {k: torch.randn(p.shape, generator=gen) for k, p in bb.parameters("all").items()},
        threshold=0.5,
    )
    z_T_raw = torch.randn((1, 4, 8, 8), generator=gen)
    stop_idx = 3

    selected_keys, params = configure_trainable_params(bb, "xattn")
    sel_map = {k: bb.parameters("all")[k] for k in selected_keys}
    teacher = bb.unet.__class__.from_config(bb.unet.config)
    teacher.load_state_dict(bb.unet.state_dict())
    teacher.eval()
    teacher.requires_grad_(False)

    fixed_t = torch.tensor(650, dtype=torch.long)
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
        negative_guidance=1.0,
        precomputed_timestep=fixed_t,
    )
    loss_ours.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    apply_gradient_mask(sel_map, mask)
    ours_grads = {k: sel_map[k].grad.detach().cpu().clone() for k in selected_keys}

    loss_ref, ref_grads = ref_esd_masked_step_loss_and_grads(
        teacher,
        bb.scheduler.config,
        uncond_emb=uncond_tok,
        erase_emb=erase_tok,
        anchor_emb=uncond_tok,
        z_T_raw=z_T_raw,
        stop_index=stop_idx,
        t_ddpm=fixed_t,
        mask=mask,
        selector="xattn",
        sampling_steps=10,
        start_guidance=3.0,
        eta=1.0,
        max_grad_norm=1.0,
    )

    assert abs(float(loss_ours.item()) - loss_ref) <= 1e-6
    for k in ours_grads:
        assert _rel_grad_error(ours_grads[k], ref_grads[k]) <= 1e-5
        inactive = mask[k] == 0.0
        if inactive.any():
            assert float(ours_grads[k][inactive].abs().max().item()) == 0.0


def test_salun_runner_self_generated_and_dir_loading_and_roundtrip(
    tiny_dir: Path, tmp_path: Path
) -> None:
    registry = load_registry(Path(__file__).resolve().parents[1] / "methods")
    assert "salun" in registry

    # 1. Self-generated dataset + full Runner DONE.json + load_delta round-trip
    out_self = tmp_path / "run_self"
    spec_self = RunSpec(
        method="salun",
        backbone=BackboneRef(id="tiny", path=tiny_dir, dtype="float32"),
        erase=["nudity"],
        anchor="person wearing clothes",
        preserve=["person wearing clothes"],
        preset="nudity_paper",
        hparams={
            "num_forget_images": 4,
            "num_remain_images": 4,
            "image_size": 32,
            "data_sampling_steps": 2,
            "data_batch_size": 2,
            "mask_batch_size": 2,
            "batch_size": 2,
            "epochs": 2,
            "lr": 1e-4,
        },
        seed=7,
        device="cpu",
        out_dir=out_self,
    )
    done = run_spec(spec_self, method_module=salun, presets=registry["salun"].presets)
    assert done.status == "ok"
    assert (out_self / "DONE.json").is_file()
    assert (out_self / "edited.safetensors").is_file()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["max_masked_out_abs_diff"] == 0.0
    assert done.metrics["n_steps"] == 4
    assert 0.45 <= done.metrics["mask_active_fraction_all_unet"] <= 0.55

    # Round-trip delta into fresh backbone
    bb_fresh = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    bb_fresh.load_delta(out_self)
    bb_edited = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    salun_hp = salun.HParams(**{**registry["salun"].presets["nudity_paper"], **spec_self.hparams})
    salun.run(bb_edited, spec_self, salun_hp, logging.getLogger("test.repeat"))
    for k, p in bb_fresh.parameters("all").items():
        assert torch.allclose(p, bb_edited.parameters("all")[k], atol=1e-6)

    # 2. Pre-populated forget_data_dir & remain_data_dir path
    fdir = tmp_path / "f_imgs"
    rdir = tmp_path / "r_imgs"
    fdir.mkdir()
    rdir.mkdir()
    for idx in range(2):
        Image.new("RGB", (32, 32), color=(200 - idx * 30, 50, 50)).save(fdir / f"f_{idx}.png")
        Image.new("RGB", (32, 32), color=(50, 200 - idx * 30, 50)).save(rdir / f"r_{idx}.png")

    spec_dir = RunSpec(
        method="salun",
        backbone=BackboneRef(id="tiny", path=tiny_dir, dtype="float32"),
        erase=["tench"],
        anchor="church",
        preserve=["church"],
        preset="imagenette_paper",
        hparams={
            "forget_data_dir": str(fdir),
            "remain_data_dir": str(rdir),
            "num_forget_images": 2,
            "num_remain_images": 2,
            "image_size": 32,
            "mask_batch_size": 2,
            "batch_size": 2,
            "epochs": 1,
        },
        seed=9,
        device="cpu",
        out_dir=tmp_path / "run_dir",
    )
    done_dir = run_spec(spec_dir, method_module=salun, presets=registry["salun"].presets)
    assert done_dir.status == "ok"
    assert done_dir.metrics["max_masked_out_abs_diff"] == 0.0
    assert len(select_parameters(bb_fresh, "full")) == len(bb_fresh.parameters("all"))
