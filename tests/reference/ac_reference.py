# MIT License — Copyright (c) 2026 CEUniverse authors
"""Independent reference transcription of Concept Ablation (AC) for test equivalence."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def reference_ac_step(
    unet: nn.Module,
    scheduler,
    *,
    latents: torch.Tensor,
    mask: torch.Tensor,
    noise: torch.Tensor,
    timesteps: torch.Tensor,
    text_embedding: torch.Tensor,
    anchor_embedding: torch.Tensor,
    model_based: bool = True,
) -> torch.Tensor:
    """Literal transcription of AC masked model-based / noise-based loss."""
    noisy_latents = scheduler.add_noise(latents, noise, timesteps)
    noise_pred = unet(noisy_latents, timesteps, text_embedding).sample
    if model_based:
        with torch.no_grad():
            anchor_pred = unet(noisy_latents, timesteps, anchor_embedding).sample
        target = anchor_pred
    else:
        target = noise

    loss = F.mse_loss(noise_pred.float(), target.float(), reduction="none")
    mask_f = mask.to(dtype=torch.float32, device=loss.device)
    return ((loss * mask_f).sum([1, 2, 3]) / mask_f.sum([1, 2, 3])).mean()
