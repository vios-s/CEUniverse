# MIT License — Copyright (c) 2026 CEUniverse authors
"""Clean-room standalone TraSCE reference oracle."""
from __future__ import annotations

import torch
import torch.nn as nn


def reference_trasce_shift(
    unet: nn.Module,
    latents_cond: torch.Tensor,
    timestep: torch.Tensor | int,
    cond_emb: torch.Tensor,
    neg_emb: torch.Tensor,
    *,
    guidance_loss_scale: float = 20.0,
    discrepancy_scale: float = 0.2,
    sigma: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute TraSCE repulsion loss and gradient shift against ``neg_emb``."""
    z = latents_cond.detach().clone().requires_grad_(True)
    eps_cond = unet(z, timestep, encoder_hidden_states=cond_emb).sample
    eps_neg = unet(z, timestep, encoder_hidden_states=neg_emb).sample
    bsz = int(z.shape[0])
    dist = torch.norm((eps_cond.float() - eps_neg.float()).reshape(bsz, -1), p=2, dim=-1)
    loss = (-guidance_loss_scale * torch.exp(-dist / sigma)).sum()
    grad = torch.autograd.grad(loss, z)[0]
    shift = discrepancy_scale * grad.detach()
    return loss.detach(), shift
