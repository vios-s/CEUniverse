# MIT License — Copyright (c) 2026 CEUniverse authors
"""Denoising guidance targets, partial DDIM trajectory rollouts, and timestep helpers."""
from __future__ import annotations

import random
from typing import Any, Literal

import torch
import torch.nn as nn
from diffusers import DDIMScheduler

from ceu.backbones.base import TextCond, unet_inputs


def cfg_combine(
    pred_uncond: torch.Tensor, pred_cond: torch.Tensor, guidance_scale: float
) -> torch.Tensor:
    """Combine unconditional and conditional predictions via standard CFG."""
    return pred_uncond + float(guidance_scale) * (pred_cond - pred_uncond)


def negative_guidance_target(
    pred_anchor: torch.Tensor, pred_erase: torch.Tensor, eta: float = 1.0
) -> torch.Tensor:
    """Compute ESD negative-guidance target: eps_anchor - eta * (eps_erase - eps_anchor)."""
    return pred_anchor - float(eta) * (pred_erase - pred_anchor)


def make_esd_ddim_scheduler(
    scheduler_config: Any, sampling_steps: int, device: str | torch.device
) -> DDIMScheduler:
    """Construct the DDIMScheduler configuration used in ESD DDIM partial rollouts."""
    sched = DDIMScheduler.from_config(
        scheduler_config,
        clip_sample=False,
        set_alpha_to_one=False,
        steps_offset=1,
    )
    sched.set_timesteps(int(sampling_steps), device=device)
    return sched


@torch.no_grad()
def partial_ddim_rollout(
    unet: nn.Module,
    scheduler: DDIMScheduler,
    latents: torch.Tensor,
    uncond_tokens: torch.Tensor | TextCond,
    cond_tokens: torch.Tensor | TextCond,
    stop_index: int,
    guidance_scale: float = 3.0,
) -> torch.Tensor:
    """Denoise initial noise latents x_T along DDIM timesteps[:stop_index] with CFG."""
    if stop_index < 0 or stop_index > len(scheduler.timesteps):
        raise ValueError(f"stop_index={stop_index} out of range for {len(scheduler.timesteps)} steps")
    if stop_index == 0:
        return latents

    was_training = unet.training
    unet.eval()
    try:
        cond_batch = unet_inputs(uncond_tokens, cond_tokens)
        cur = latents
        for timestep in scheduler.timesteps[:stop_index]:
            latent_in = scheduler.scale_model_input(cur.repeat(2, 1, 1, 1), timestep)
            noise_uncond, noise_cond = unet(latent_in, timestep, **cond_batch).sample.chunk(2)
            noise = cfg_combine(noise_uncond, noise_cond, guidance_scale)
            cur = scheduler.step(noise, timestep, cur, eta=0.0).prev_sample
        return cur
    finally:
        unet.train(was_training)


def resolve_esd_timestep(
    ddim_scheduler: DDIMScheduler,
    stop_index: int,
    *,
    mode: Literal["ddim_exact", "ddpm_bin"] = "ddim_exact",
    num_train_timesteps: int = 1000,
    rng: random.Random | None = None,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Resolve the training timestep associated with DDIM stop_index."""
    if mode == "ddim_exact":
        return ddim_scheduler.timesteps[stop_index].to(device=device, dtype=torch.long)
    if mode == "ddpm_bin":
        n_ddim = len(ddim_scheduler.timesteps)
        t_start = max(0, round((1.0 - (stop_index + 1) / n_ddim) * num_train_timesteps))
        t_end = min(
            num_train_timesteps,
            max(t_start + 1, round((1.0 - stop_index / n_ddim) * num_train_timesteps)),
        )
        gen = rng if rng is not None else random
        t_val = gen.randrange(t_start, t_end)
        return torch.tensor(t_val, device=device, dtype=torch.long)
    raise ValueError(f"unknown timestep mode: {mode!r}")
