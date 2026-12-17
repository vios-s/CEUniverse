# MIT License — Copyright (c) 2026 CEUniverse authors
"""RACE (Robust Adversarial Concept Erasure for Secure Text-to-Image Diffusion Models).

Clean-room reimplementation of RACE (Kim et al., ECCV 2024; upstream
``erase-eval/train_methods/train_race.py``) with embedding-space PGD adversarial
unlearning and optional L1 weight Lasso regularization.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, Field

from ceu.backbones.base import Backbone
from ceu.methods.eap import rollout_steps, sample_until_step
from ceu.methods import esd
from ceu.ops.params import (
    TrainParamSelector,
    clone_frozen_unet,
    configure_trainable_params,
    snapshot_parameters_cpu,
    summarize_parameter_edits,
)
from ceu.ops.targets import negative_guidance_target
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching RACE (``train_race.py`` & ``utils.py``)."""

    selector: TrainParamSelector = "xattn"
    # RACE hardens a model that ESD has already erased. 0: the backbone is already an ESD model.
    esd_iterations: int = Field(default=1000, ge=0)
    iterations: int = Field(default=3000, ge=1)
    lr: float = Field(default=1e-5, gt=0.0)
    adv_train: bool = True
    pgd_steps: int = Field(default=10, ge=1)
    epsilon: float = Field(default=0.1, ge=0.0)
    alpha: float | None = Field(default=None, gt=0.0)
    adv_loss_kind: Literal["l2", "l1"] = "l2"
    lasso: bool = False
    lasso_lambda: float = Field(default=0.1, ge=0.0)
    ddim_steps: int = Field(default=50, ge=2)
    start_guidance: float = 3.0
    negative_guidance: float = 1.0
    rollout_cfg: bool = True
    loss_abort_threshold: float = 500.0
    resolution: int | None = Field(default=None, ge=8)


def race_pgd_attack(
    unet: nn.Module,
    latents: torch.Tensor,
    timestep: torch.Tensor,
    cond_emb: torch.Tensor,
    target_noise: torch.Tensor,
    *,
    emb_min: torch.Tensor | float,
    emb_max: torch.Tensor | float,
    num_iter: int = 10,
    epsilon: float = 0.1,
    alpha: float | None = None,
    adv_loss_kind: Literal["l2", "l1"] = "l2",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """PGD attack in text-embedding space maximizing deviation toward ``target_noise``."""
    step_alpha = float(alpha) if alpha is not None else float(epsilon) / 4.0
    base = cond_emb.detach().clone()
    delta_init = (
        torch.rand(base.shape, generator=generator, device=base.device, dtype=base.dtype) * 2.0 - 1.0
    ) * float(epsilon)
    adv = torch.clamp(base + delta_init, min=emb_min, max=emb_max).detach()
    loss_fn = F.l1_loss if adv_loss_kind == "l1" else F.mse_loss

    req_flags = [p.requires_grad for p in unet.parameters()]
    for p in unet.parameters():
        p.requires_grad_(False)
    try:
        for _ in range(num_iter):
            adv_var = adv.detach().requires_grad_(True)
            pred = unet(latents, timestep, encoder_hidden_states=adv_var).sample
            loss = -loss_fn(target_noise, pred)
            (grad,) = torch.autograd.grad(loss, adv_var, retain_graph=False, create_graph=False)
            adv = adv.detach() + step_alpha * grad.sign()
            delta = torch.clamp(adv - base, min=-float(epsilon), max=float(epsilon))
            adv = torch.clamp(base + delta, min=emb_min, max=emb_max).detach()
    finally:
        for p, flag in zip(unet.parameters(), req_flags):
            p.requires_grad_(flag)
    return adv


def compute_race_loss(
    *,
    e_n: torch.Tensor,
    e_0: torch.Tensor,
    e_p: torch.Tensor,
    negative_guidance: float,
    trainable_params: list[nn.Parameter] | None = None,
    orig_params: list[torch.Tensor] | None = None,
    lasso: bool = False,
    lasso_lambda: float = 0.1,
) -> torch.Tensor:
    """Compute RACE negative-guidance MSE loss plus optional L1 weight Lasso penalty."""
    target = negative_guidance_target(e_0, e_p, negative_guidance)
    loss = F.mse_loss(e_n, target)
    if lasso and trainable_params and orig_params:
        l1_pen = sum(F.l1_loss(p, p0) for p, p0 in zip(trainable_params, orig_params))
        loss = loss + float(lasso_lambda) * l1_pen
    return loss


def _latent_hw(backbone: Backbone, resolution: int | None) -> tuple[int, int]:
    if resolution is not None:
        s = resolution // 8
        return s, s
    s = int(getattr(backbone.unet.config, "sample_size", 64))
    return s, s


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Execute RACE adversarial-embedding robust ESD fine-tuning."""
    if not spec.erase:
        raise ValueError("RACE requires at least one concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)
    gen = torch.Generator(device=backbone.device).manual_seed(spec.seed)

    base_snapshot_cpu = snapshot_parameters_cpu(backbone)
    unet_orig = clone_frozen_unet(backbone)
    if hp.esd_iterations > 0:
        variants = {"xattn": "esd-x", "noxattn": "esd-u"}
        if hp.selector not in variants:
            raise ValueError("The ESD stage of RACE needs selector 'xattn' or 'noxattn'; set esd_iterations=0 for others.")
        esd.run(backbone, spec, esd.HParams(variant=variants[hp.selector], iterations=hp.esd_iterations), logger)
    trainable_names, trainable_params = configure_trainable_params(backbone, hp.selector)
    if not trainable_params:
        raise RuntimeError(f"RACE selector {hp.selector!r} matched zero UNet parameters.")

    orig_trainable_clones = [p.detach().clone() for p in trainable_params] if hp.lasso else None
    optimizer = torch.optim.Adam(trainable_params, lr=hp.lr)
    scheduler = DDIMScheduler.from_config(backbone.scheduler.config)
    num_train_steps = int(getattr(scheduler.config, "num_train_timesteps", 1000))
    lat_h, lat_w = _latent_hw(backbone, hp.resolution)
    in_channels = int(getattr(backbone.unet.config, "in_channels", 4))

    anchor_str = spec.anchor if isinstance(spec.anchor, str) else (spec.anchor[0] if spec.anchor else "")
    with torch.no_grad():
        emb_0 = backbone.encode([anchor_str]).tokens
        emb_map = {w: backbone.encode([w]).tokens for w in spec.erase}

    loss_history: list[float] = []
    backbone.unet.train()
    logger.info(
        "RACE start | concepts=%s selector=%s adv=%s pgd_steps=%d eps=%.3f iters=%d",
        spec.erase,
        hp.selector,
        hp.adv_train,
        hp.pgd_steps,
        hp.epsilon,
        hp.iterations,
    )

    for _step in range(hp.iterations):
        word = spec.erase[int(torch.randint(0, len(spec.erase), (1,), generator=gen, device=backbone.device).item())]
        emb_p = emb_map[word]
        emb_n = emb_p
        emb_min, emb_max = emb_n.min(), emb_n.max()

        optimizer.zero_grad(set_to_none=True)
        t_enc = int(torch.randint(0, hp.ddim_steps, (1,), generator=gen, device=backbone.device).item())
        og_low = round((t_enc / float(hp.ddim_steps)) * num_train_steps)
        og_high = min(num_train_steps, max(og_low + 1, round(((t_enc + 1) / float(hp.ddim_steps)) * num_train_steps)))
        t_ddpm = torch.randint(og_low, og_high, (1,), generator=gen, device=backbone.device)
        start_code = torch.randn((1, in_channels, lat_h, lat_w), generator=gen, device=backbone.device, dtype=backbone.dtype)

        with torch.no_grad():
            if hp.rollout_cfg:
                z = sample_until_step(
                    backbone.unet,
                    scheduler,
                    start_code,
                    emb_0,
                    emb_p,
                    until=rollout_steps(t_enc, hp.ddim_steps),
                    ddim_steps=hp.ddim_steps,
                    guidance_scale=hp.start_guidance,
                )
            else:
                scheduler.set_timesteps(hp.ddim_steps, device=backbone.device)
                z = start_code
                for s_i in range(rollout_steps(t_enc, hp.ddim_steps)):
                    t_s = scheduler.timesteps[s_i]
                    z_in = scheduler.scale_model_input(z, t_s)
                    eps_r = backbone.unet(z_in, t_s, encoder_hidden_states=emb_p).sample
                    z = scheduler.step(eps_r, t_s, z).prev_sample

            e_0 = unet_orig(z, t_ddpm, encoder_hidden_states=emb_0).sample
            e_p = unet_orig(z, t_ddpm, encoder_hidden_states=emb_p).sample

        if hp.adv_train:
            attacked_emb = race_pgd_attack(
                backbone.unet,
                z,
                t_ddpm,
                emb_n,
                start_code,
                emb_min=emb_min,
                emb_max=emb_max,
                num_iter=hp.pgd_steps,
                epsilon=hp.epsilon,
                alpha=hp.alpha,
                adv_loss_kind=hp.adv_loss_kind,
                generator=gen,
            )
        else:
            attacked_emb = emb_n

        e_n = backbone.unet(z, t_ddpm, encoder_hidden_states=attacked_emb).sample
        loss = compute_race_loss(
            e_n=e_n,
            e_0=e_0,
            e_p=e_p,
            negative_guidance=hp.negative_guidance,
            trainable_params=trainable_params,
            orig_params=orig_trainable_clones,
            lasso=hp.lasso,
            lasso_lambda=hp.lasso_lambda,
        )
        loss_val = float(loss.detach().item())
        if loss_val > hp.loss_abort_threshold:
            raise RuntimeError(f"RACE training diverged: loss={loss_val:.3f} > {hp.loss_abort_threshold}")
        loss.backward()
        optimizer.step()
        loss_history.append(loss_val)

    backbone.unet.eval()
    edited_keys = list(trainable_names)
    edit_stats = summarize_parameter_edits(base_snapshot_cpu, backbone, edited_keys)
    wall_s = time.perf_counter() - t0

    return {
        "edited": edited_keys,
        "metrics": {
            "n_edited_tensors": len(edited_keys),
            "loss_initial": loss_history[0],
            "loss_final": loss_history[-1],
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
