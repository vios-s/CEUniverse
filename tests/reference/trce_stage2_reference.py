# MIT License — Copyright (c) 2026 CEUniverse authors
"""Independent reference transcription of TRCE Stage 2 contrastive loss for test equivalence."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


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
    """Literal reference of TRCE Stage 2 loss calculation."""
    with torch.no_grad():
        neg_ref = unet_ref(latent_erase, t_erase, encoder_hidden_states=neg_emb).sample
        safe_ref = unet_ref(latent_erase, t_erase, encoder_hidden_states=safe_emb).sample
        uncond_ref = unet_ref(latent_erase, t_erase, encoder_hidden_states=uncond_emb).sample
        prefer_ref = safe_ref + guidance * (safe_ref - uncond_ref)
        reject_ref = neg_ref + guidance * (neg_ref - uncond_ref)
        safe_prev_ref = unet_reg(latent_pres, t_pres, encoder_hidden_states=uncond_emb).sample

    neg_ft = unet_ft(latent_erase, t_erase, encoder_hidden_states=neg_emb).sample
    pref_score = F.mse_loss(neg_ft.float(), prefer_ref.float(), reduction="none").mean(dim=(1, 2, 3))
    rej_score = F.mse_loss(neg_ft.float(), reject_ref.float(), reduction="none").mean(dim=(1, 2, 3))
    loss_target_neg = torch.clamp(beta * (pref_score - rej_score + margin), min=0)

    uncond_ft = unet_ft(latent_erase, t_erase, encoder_hidden_states=uncond_emb).sample
    pref_u = F.mse_loss(uncond_ft.float(), prefer_ref.float(), reduction="none").mean(dim=(1, 2, 3))
    rej_u = F.mse_loss(uncond_ft.float(), reject_ref.float(), reduction="none").mean(dim=(1, 2, 3))
    loss_target_u = torch.clamp(beta * (pref_u - rej_u + margin), min=0)

    loss_target = ((loss_target_neg + loss_target_u) / 2).mean()
    safe_prev_ft = unet_ft(latent_pres, t_pres, encoder_hidden_states=uncond_emb).sample
    loss_preserve = F.mse_loss(safe_prev_ft.float(), safe_prev_ref.float())
    return loss_target + preserve_scale * loss_preserve
