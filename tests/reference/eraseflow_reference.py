# MIT License — Copyright (c) 2026 CEUniverse authors
"""Independent check for EraseFlow (NeurIPS 2025, arXiv:2511.00804), derived from published equations.

Contains no upstream code. The forward kernel is the stochastic DDIM step (Song et al., arXiv:2010.02502,
Eqs. 12 and 16), the backward kernel is the DDPM noising step between the two timesteps
(Ho et al., arXiv:2006.11239, Eq. 2), and the loss is GFlowNet trajectory balance (Malkin et al.,
arXiv:2201.13259). Densities come from ``torch.distributions``, averaged over latent elements.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from diffusers import DDIMScheduler
from torch.distributions import Normal


def reference_ddim_step_with_logprob(
    scheduler: DDIMScheduler,
    model_output: torch.Tensor,
    timestep: torch.Tensor,
    sample: torch.Tensor,
    eta: float = 1.0,
    prev_sample: torch.Tensor | None = None,
    calculate_pb: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (x_prev, log p_F(x_prev | x_t), log p_B(x_t | x_prev)) for epsilon prediction."""
    assert scheduler.config.prediction_type == "epsilon"
    stride = scheduler.config.num_train_timesteps // scheduler.num_inference_steps
    t_prev = (timestep - stride).clamp(min=0)
    shape = (-1,) + (1,) * (sample.ndim - 1)
    a_t = scheduler.alphas_cumprod[timestep].view(shape)
    a_prev = scheduler.alphas_cumprod[t_prev].view(shape)

    sigma = eta * ((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)).sqrt()
    x0 = (sample - (1 - a_t).sqrt() * model_output) / a_t.sqrt()
    if scheduler.config.clip_sample:
        bound = scheduler.config.clip_sample_range
        x0 = x0.clamp(-bound, bound)
    forward = Normal(a_prev.sqrt() * x0 + (1 - a_prev - sigma**2).sqrt() * model_output, sigma)
    x_prev = forward.sample() if prev_sample is None else prev_sample
    log_pf = forward.log_prob(x_prev).flatten(1).mean(1)
    if not calculate_pb:
        return x_prev, log_pf, torch.zeros_like(log_pf)
    backward = Normal((a_t / a_prev).sqrt() * x_prev, (1 - a_t / a_prev).sqrt())
    return x_prev, log_pf, backward.log_prob(sample).flatten(1).mean(1)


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
    """Trajectory balance: (log Z + sum_t (log p_F - log p_B) - log reward)^2 over the chosen steps."""
    residual = z_model - logbeta
    for i in indices:
        x, t = latents[:, i], timesteps[:, i]
        null = unet(x, t, encoder_hidden_states=uncond_emb).sample
        cond = unet(x, t, encoder_hidden_states=erase_emb).sample
        guided = (1 - guidance_scale) * null + guidance_scale * cond
        _, log_pf, log_pb = reference_ddim_step_with_logprob(
            scheduler, guided, t, x, eta=eta, prev_sample=next_latents[:, i]
        )
        residual = residual + log_pf - log_pb
    return residual.square().mean()
