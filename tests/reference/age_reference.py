# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for AGE primal/dual x0-space losses."""
from __future__ import annotations

import torch
import torch.nn as nn


def reference_age_step(
    unet_student: nn.Module,
    orig_unet: nn.Module,
    z_c_e: torch.Tensor,
    z_c_t: torch.Tensor,
    t_ddpm: torch.Tensor,
    emb_0: torch.Tensor,
    emb_c_e: torch.Tensor,
    emb_c_t: torch.Tensor,
    alpha_bar: torch.Tensor,
    *,
    negative_guidance: float = 1.0,
    age_lambda: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference computation of AGE primal (UNet) and dual (pi) objectives."""
    mse = nn.MSELoss()
    with torch.no_grad():
        eps_0 = orig_unet(z_c_e, t_ddpm, encoder_hidden_states=emb_0).sample
        eps_e_o = orig_unet(z_c_e, t_ddpm, encoder_hidden_states=emb_c_e).sample
        eps_t_o = orig_unet(z_c_t, t_ddpm, encoder_hidden_states=emb_c_t).sample

    eps_e = unet_student(z_c_e, t_ddpm, encoder_hidden_states=emb_c_e).sample
    eps_t = unet_student(z_c_t, t_ddpm, encoder_hidden_states=emb_c_t).sample

    s_ab = torch.sqrt(alpha_bar)
    s_1m = torch.sqrt(1.0 - alpha_bar)
    x0_e = (z_c_e - s_1m * eps_e) / s_ab
    x0_t = (z_c_t - s_1m * eps_t) / s_ab
    x0_e_o = (z_c_e - s_1m * eps_e_o) / s_ab
    x0_0_o = (z_c_e - s_1m * eps_0) / s_ab
    x0_t_o = (z_c_t - s_1m * eps_t_o) / s_ab

    primal = mse(x0_e, x0_0_o - negative_guidance * (x0_e_o - x0_0_o)) + age_lambda * mse(x0_t, x0_t_o)
    dual = -mse(x0_e, x0_0_o) - age_lambda * mse(x0_t, x0_t_o)
    return primal, dual
