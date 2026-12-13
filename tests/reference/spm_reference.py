# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for SPM loss and Facilitated Transport anchoring."""
from __future__ import annotations

import torch
import torch.nn as nn


def reference_spm_step(
    unet_student: nn.Module,
    unet_teacher: nn.Module,
    scheduler,
    timestep: torch.Tensor | int,
    latents: torch.Tensor,
    target_emb: torch.Tensor,
    pos_emb: torch.Tensor,
    neutral_emb: torch.Tensor,
    uncond_emb: torch.Tensor,
    anchor_uncond: torch.Tensor,
    anchor_cond: torch.Tensor,
    *,
    train_guidance_scale: float = 1.0,
    negative_guidance: float = 1.0,
    la_strength: float = 1000.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Reference step comparing a student PEFT/adapted UNet against a frozen teacher UNet."""
    mse = nn.MSELoss()

    def _pred(model: nn.Module, x: torch.Tensor, u: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        x_in = torch.cat([x, x], dim=0)
        x_in = scheduler.scale_model_input(x_in, timestep)
        p = model(x_in, timestep, encoder_hidden_states=torch.cat([u, c], dim=0)).sample
        pu, pc = p.chunk(2, dim=0)
        return pu + train_guidance_scale * (pc - pu)

    with torch.no_grad():
        pos_l = _pred(unet_teacher, latents, uncond_emb, pos_emb)
        neu_l = _pred(unet_teacher, latents, uncond_emb, neutral_emb)
        repeat = anchor_cond.shape[0] // latents.shape[0]
        anchor_ori = _pred(unet_teacher, latents.repeat(repeat, 1, 1, 1), anchor_uncond, anchor_cond)

    tgt_l = _pred(unet_student, latents, uncond_emb, target_emb)
    anchor_stu = _pred(unet_student, latents.repeat(repeat, 1, 1, 1), anchor_uncond, anchor_cond)

    erase_loss = mse(tgt_l, neu_l - negative_guidance * (pos_l - neu_l))
    anchoring_loss = mse(anchor_stu, anchor_ori)
    total = erase_loss + la_strength * anchoring_loss
    return total, {
        "erase": float(erase_loss.item()),
        "anchoring": float(anchoring_loss.item()),
        "total": float(total.item()),
    }
