# MIT License — Copyright (c) 2026 CEUniverse authors
"""Independent check for the TRCE Stage 2 objective (Chen et al., ICCV 2025, arXiv:2503.07389).

Contains no upstream code. With squared distances to a preferred target P and a rejected target R,

    d(f, P) - d(f, R) = mean((R - P) * (2 f - P - R)),

so each hinge term is evaluated in this linear form rather than as a difference of two MSE losses.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def reference_trce_stage2_step(
    unet_ft: nn.Module,
    unet_ref: nn.Module,
    unet_reg: nn.Module,
    *,
    latent_erase: torch.Tensor,
    t_erase: torch.Tensor,
    latent_pres: torch.Tensor,
    t_pres: torch.Tensor,
    uncond_emb: torch.Tensor,
    neg_emb: torch.Tensor,
    safe_emb: torch.Tensor,
    guidance: float = 15.0,
    beta: float = 1.0,
    margin: float = 0.01,
    preserve_scale: float = 100.0,
) -> torch.Tensor:
    """Contrastive hinge on the conditional and unconditional branches plus the preservation term."""

    def eps(unet: nn.Module, x: torch.Tensor, t: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        return unet(x, t, encoder_hidden_states=emb).sample

    with torch.no_grad():
        null, safe, neg = (eps(unet_ref, latent_erase, t_erase, e) for e in (uncond_emb, safe_emb, neg_emb))
        prefer = (1 + guidance) * safe - guidance * null
        reject = (1 + guidance) * neg - guidance * null
        kept = eps(unet_reg, latent_pres, t_pres, uncond_emb)

    total = preserve_scale * (eps(unet_ft, latent_pres, t_pres, uncond_emb) - kept).square().mean()
    for emb in (neg_emb, uncond_emb):
        pred = eps(unet_ft, latent_erase, t_erase, emb)
        gap = ((reject - prefer) * (2 * pred - prefer - reject)).flatten(1).mean(1)
        total = total + 0.5 * torch.relu(beta * (gap + margin)).mean()
    return total
