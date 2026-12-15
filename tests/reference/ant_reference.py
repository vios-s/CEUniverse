# Non-commercial mathematical test oracle for ANT (lileyang1210/ANT, NTU NTUITIVE Non-Commercial).
# For research/test verification only; see src/ceu/methods_nc/LICENSE-NONCOMMERCIAL.md.
"""Standalone clean-room reference oracle for ANT early/late trajectory losses."""
from __future__ import annotations

import torch
import torch.nn as nn


def reference_ant_loss(
    unet_student: nn.Module,
    orig_unet: nn.Module,
    z_plus: torch.Tensor,
    z_minus: torch.Tensor,
    t_plus: torch.Tensor,
    t_minus: torch.Tensor,
    emb_0: torch.Tensor,
    emb_p: torch.Tensor,
    emb_n: torch.Tensor,
    *,
    negative_guidance: float = 1.0,
    alpha_1: float = 1.0,
    alpha_2: float = 0.5,
    detach_uncond_reg: bool = False,
) -> torch.Tensor:
    mse = nn.MSELoss()
    with torch.no_grad():
        e_0_plus = orig_unet(z_plus, t_plus, encoder_hidden_states=emb_0).sample
        e_0_minus = orig_unet(z_minus, t_minus, encoder_hidden_states=emb_0).sample
        e_p_plus = orig_unet(z_plus, t_plus, encoder_hidden_states=emb_p).sample
        e_p_minus = orig_unet(z_minus, t_minus, encoder_hidden_states=emb_p).sample

    if detach_uncond_reg:
        with torch.no_grad():
            e_n0_plus = unet_student(z_plus, t_plus, encoder_hidden_states=emb_0).sample
            e_n0_minus = unet_student(z_minus, t_minus, encoder_hidden_states=emb_0).sample
    else:
        e_n0_plus = unet_student(z_plus, t_plus, encoder_hidden_states=emb_0).sample
        e_n0_minus = unet_student(z_minus, t_minus, encoder_hidden_states=emb_0).sample

    e_n_plus = unet_student(z_plus, t_plus, encoder_hidden_states=emb_n).sample
    e_n_minus = unet_student(z_minus, t_minus, encoder_hidden_states=emb_n).sample

    loss_1 = mse(e_n_plus, e_0_plus + negative_guidance * (e_p_plus - e_0_plus))
    loss_3 = mse(e_n_minus, e_0_minus - negative_guidance * (e_p_minus - e_0_minus))
    loss_2 = mse(e_0_plus, e_n0_plus)
    loss_4 = mse(e_0_minus, e_n0_minus)
    return loss_3 + alpha_2 * loss_4 + alpha_1 * (loss_1 + alpha_2 * loss_2)
