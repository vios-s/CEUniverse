# MIT License — Copyright (c) 2026 CEUniverse authors
"""Independent reference transcription of AdvUnlearn outer unlearning + retain loss."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler

from ceu.ops.targets import partial_ddim_rollout


def reference_advunlearn_outer_step(
    unet_cur: nn.Module,
    unet_orig: nn.Module,
    text_encoder_cur: nn.Module,
    text_encoder_orig: nn.Module,
    scheduler: DDIMScheduler,
    *,
    emb_0: torch.Tensor,
    emb_p: torch.Tensor,
    latents_z_T: torch.Tensor,
    stop_index: int,
    t_ddpm: torch.Tensor,
    word_input_ids: torch.Tensor,
    retain_input_ids: torch.Tensor | None = None,
    retain_z_T: torch.Tensor | None = None,
    negative_guidance: float = 1.0,
    start_guidance: float = 3.0,
    retain_loss_w: float = 1.0,
) -> torch.Tensor:
    """Literal reference of AdvUnlearn outer step (warmup word path + reg retain path)."""
    with torch.no_grad():
        z_t = partial_ddim_rollout(
            unet_cur, scheduler, latents_z_T, emb_0, emb_p, stop_index, guidance_scale=start_guidance
        )
        z_in = scheduler.scale_model_input(z_t, t_ddpm)
        e_0 = unet_orig(z_in, t_ddpm, encoder_hidden_states=emb_0).sample
        e_p = unet_orig(z_in, t_ddpm, encoder_hidden_states=emb_p).sample
        target = e_0 - negative_guidance * (e_p - e_0)

    emb_n = text_encoder_cur(input_ids=word_input_ids)[0]
    e_n = unet_cur(z_in, t_ddpm, encoder_hidden_states=emb_n).sample
    loss = F.mse_loss(e_n.float(), target.float())

    if retain_input_ids is not None and retain_z_T is not None and retain_loss_w > 0.0:
        bs_r = retain_input_ids.shape[0]
        with torch.no_grad():
            ret_emb_orig = text_encoder_orig(input_ids=retain_input_ids)[0]
            ret_z = partial_ddim_rollout(
                unet_cur,
                scheduler,
                retain_z_T,
                emb_0.repeat(bs_r, 1, 1),
                ret_emb_orig,
                stop_index,
                guidance_scale=start_guidance,
            )
            ret_in = scheduler.scale_model_input(ret_z, t_ddpm)
            ret_e_orig = unet_orig(ret_in, t_ddpm, encoder_hidden_states=ret_emb_orig).sample
        ret_emb_cur = text_encoder_cur(input_ids=retain_input_ids)[0]
        ret_e_cur = unet_cur(ret_in, t_ddpm, encoder_hidden_states=ret_emb_cur).sample
        loss = loss + retain_loss_w * F.mse_loss(ret_e_cur.float(), ret_e_orig.float())
    return loss
