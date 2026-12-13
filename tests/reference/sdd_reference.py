# MIT License — Copyright (c) 2026 CEUniverse authors
"""Independent reference transcription of Safe Self-Distillation (SDD) for test equivalence."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler


def reference_sdd_step(
    unet_student: nn.Module,
    unet_ema: nn.Module,
    scheduler: DDIMScheduler,
    *,
    uncond_emb: torch.Tensor,
    erase_emb: torch.Tensor,
    anchor_emb: torch.Tensor,
    z_T: torch.Tensor,
    stop_index: int,
    t_ddpm: torch.Tensor,
    start_guidance: float = 7.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Literal reference of SDD trajectory sampling + F.mse_loss(e_s, e_0.detach())."""
    cur = z_T.clone()
    with torch.no_grad():
        cond_pair = torch.cat([uncond_emb, erase_emb], dim=0)
        for ts in scheduler.timesteps[:stop_index]:
            lat_in = scheduler.scale_model_input(torch.cat([cur, cur], dim=0), ts)
            u_out, c_out = unet_ema(lat_in, ts, encoder_hidden_states=cond_pair).sample.chunk(2)
            noise = u_out + start_guidance * (c_out - u_out)
            cur = scheduler.step(noise, ts, cur, eta=0.0).prev_sample

        lat_anchor = scheduler.scale_model_input(cur, t_ddpm[0])
        e_0 = unet_student(lat_anchor, t_ddpm, encoder_hidden_states=anchor_emb).sample

    lat_erase = scheduler.scale_model_input(cur, t_ddpm[0])
    e_s = unet_student(lat_erase, t_ddpm, encoder_hidden_states=erase_emb).sample
    loss = F.mse_loss(e_s.float(), e_0.detach().float())
    return loss, e_s, e_0
