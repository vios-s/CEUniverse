# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for EAP x0-space loss and Gumbel preserve step."""
from __future__ import annotations

import torch
import torch.nn as nn


def reference_eap_losses(
    unet_student: nn.Module,
    unet_orig: nn.Module,
    z: torch.Tensor,
    z_r: torch.Tensor,
    t_ddpm: torch.Tensor,
    emb_0: torch.Tensor,
    emb_n: torch.Tensor,
    emb_r: torch.Tensor,
    alpha_bar: torch.Tensor,
    *,
    negative_guidance: float = 1.0,
    preserve_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference step computing exact x0 projections + erase & preserve MSE losses."""
    mse = nn.MSELoss()
    with torch.no_grad():
        e_0 = unet_orig(z, t_ddpm, encoder_hidden_states=emb_0).sample
        e_n = unet_orig(z, t_ddpm, encoder_hidden_states=emb_n).sample
        e_r = unet_orig(z_r, t_ddpm, encoder_hidden_states=emb_r).sample

    e_n_stu = unet_student(z, t_ddpm, encoder_hidden_states=emb_n).sample
    e_r_stu = unet_student(z_r, t_ddpm, encoder_hidden_states=emb_r).sample

    sqrt_ab = torch.sqrt(alpha_bar)
    sqrt_1m_ab = torch.sqrt(1.0 - alpha_bar)
    z_n_stu_0 = (z - sqrt_1m_ab * e_n_stu) / sqrt_ab
    z_r_stu_0 = (z_r - sqrt_1m_ab * e_r_stu) / sqrt_ab
    z_n_org_0 = (z - sqrt_1m_ab * e_n) / sqrt_ab
    z_0_org_0 = (z - sqrt_1m_ab * e_0) / sqrt_ab
    z_r_org_0 = (z_r - sqrt_1m_ab * e_r) / sqrt_ab

    erase_loss = mse(z_n_stu_0, z_0_org_0 - negative_guidance * (z_n_org_0 - z_0_org_0))
    preserve_loss = mse(z_r_stu_0, z_r_org_0)
    return erase_loss + preserve_weight * preserve_loss, preserve_loss
