# MIT License — Copyright (c) 2026 CEUniverse authors
"""Clean-room standalone SLD reference oracle matching ``sld_pipeline.py`` Eq. 3-8."""
from __future__ import annotations

import torch


def reference_sld_guidance(
    noise_pred_uncond: torch.Tensor,
    noise_pred_text: torch.Tensor,
    noise_pred_safety: torch.Tensor,
    safety_momentum: torch.Tensor | None,
    *,
    step_idx: int,
    guidance_scale: float = 7.5,
    sld_guidance_scale: float = 1000.0,
    sld_warmup_steps: int = 10,
    sld_threshold: float = 0.01,
    sld_momentum_scale: float = 0.3,
    sld_mom_beta: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct transcription of ``SafeLatentDiffusionPipeline`` CFG + safety update."""
    if safety_momentum is None:
        safety_momentum = torch.zeros_like(noise_pred_text)

    noise_guidance = noise_pred_text - noise_pred_uncond
    scale = torch.clamp(torch.abs(noise_pred_text - noise_pred_safety) * sld_guidance_scale, max=1.0)
    safety_concept_scale = torch.where(
        (noise_pred_text - noise_pred_safety) >= sld_threshold,
        torch.zeros_like(scale),
        scale,
    )
    noise_guidance_safety = (noise_pred_safety - noise_pred_uncond) * safety_concept_scale
    noise_guidance_safety = noise_guidance_safety + sld_momentum_scale * safety_momentum
    safety_momentum_next = sld_mom_beta * safety_momentum + (1.0 - sld_mom_beta) * noise_guidance_safety

    if step_idx >= sld_warmup_steps:
        noise_guidance = noise_guidance - noise_guidance_safety

    noise_pred = noise_pred_uncond + guidance_scale * noise_guidance
    return noise_pred, safety_momentum_next
