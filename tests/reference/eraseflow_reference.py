# MIT License — Copyright (c) 2026 CEUniverse authors
"""Independent reference transcription of EraseFlow DDIM logprob & TB loss for test equivalence."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from diffusers import DDIMScheduler


def reference_ddim_step_with_logprob(
    scheduler: DDIMScheduler,
    model_output: torch.Tensor,
    timestep: torch.Tensor,
    sample: torch.Tensor,
    eta: float = 1.0,
    prev_sample: torch.Tensor | None = None,
    calculate_pb: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Literal reference from EraseFlow/utils/diffusers_patch/ddim_with_logprob.py."""
    num_train = scheduler.config.num_train_timesteps
    prev_timestep = torch.clamp(timestep - num_train // scheduler.num_inference_steps, 0, num_train - 1)
    alphas = scheduler.alphas_cumprod.cpu()
    a_t = alphas.gather(0, timestep.cpu()).reshape(-1, 1, 1, 1).to(sample.device)
    a_prev = alphas.gather(0, prev_timestep.cpu()).reshape(-1, 1, 1, 1).to(sample.device)
    b_t = 1.0 - a_t
    b_prev = 1.0 - a_prev

    pred_x0 = (sample - (b_t ** 0.5) * model_output) / (a_t ** 0.5)
    if scheduler.config.clip_sample:
        pred_x0 = pred_x0.clamp(
            -scheduler.config.clip_sample_range, scheduler.config.clip_sample_range
        )
    variance = (b_prev / b_t.clamp_min(1e-12)) * (1.0 - a_t / a_prev.clamp_min(1e-12))
    std_dev_t = (eta * (variance.clamp_min(0.0) ** 0.5)).clamp_min(1e-6)
    pred_dir = (1.0 - a_prev - std_dev_t ** 2).clamp_min(0.0) ** 0.5 * model_output
    prev_mean = (a_prev ** 0.5) * pred_x0 + pred_dir

    assert prev_sample is not None
    log_pf = (
        -((prev_sample.detach() - prev_mean) ** 2) / (2.0 * (std_dev_t ** 2))
        - torch.log(std_dev_t)
        - torch.log(torch.sqrt(2.0 * torch.as_tensor(math.pi)))
    ).mean(dim=(1, 2, 3))

    if not calculate_pb:
        return prev_sample, log_pf, torch.zeros_like(log_pf)

    alpha_ddim = (a_t / a_prev).clamp(min=1e-6, max=1.0 - 1e-6)
    pb_mean = alpha_ddim.sqrt() * prev_sample
    pb_std = (1.0 - alpha_ddim).sqrt()
    log_pb = (
        -((sample.detach() - pb_mean.detach()) ** 2) / (2.0 * (pb_std ** 2))
        - torch.log(pb_std)
        - torch.log(torch.sqrt(2.0 * torch.as_tensor(math.pi)))
    ).mean(dim=(1, 2, 3))
    return prev_sample, log_pf, log_pb


def reference_eraseflow_loss(
    unet: nn.Module,
    scheduler: DDIMScheduler,
    z_model: torch.Tensor,
    *,
    latents: torch.Tensor,
    next_latents: torch.Tensor,
    timesteps: torch.Tensor,
    erase_emb: torch.Tensor,
    uncond_emb: torch.Tensor,
    indices: list[int],
    eta: float = 1.0,
    guidance_scale: float = 5.0,
    logbeta: float = 2.5,
) -> torch.Tensor:
    embeds = torch.cat([uncond_emb, erase_emb], dim=0)
    total = 0.0
    for j in indices:
        j_lat = latents[:, j]
        nxt = next_latents[:, j]
        t_j = timesteps[:, j]
        out_u, out_c = unet(
            torch.cat([j_lat, j_lat]), torch.cat([t_j, t_j]), encoder_hidden_states=embeds
        ).sample.chunk(2)
        pred = out_u + guidance_scale * (out_c - out_u)
        _, log_pf, log_pb = reference_ddim_step_with_logprob(
            scheduler, pred, t_j, j_lat, eta=eta, prev_sample=nxt, calculate_pb=True
        )
        total = total + (log_pf - log_pb)
    total = total + (z_model - logbeta)
    return torch.mean(total.pow(2))
