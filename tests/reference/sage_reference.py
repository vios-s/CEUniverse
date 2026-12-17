# MIT License — Copyright (c) 2026 CEUniverse authors
"""Independent reference transcription of SAGE loss terms for unit test equivalence."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler

from ceu.ops.targets import partial_ddim_rollout


def reference_sim_score(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_n = a.float() / a.float().norm(p=2, dim=-1, keepdim=True)
    b_n = b.float() / b.float().norm(p=2, dim=-1, keepdim=True)
    return torch.matmul(b_n, a_n.T)


def reference_sage_step(
    unet_cur: nn.Module,
    unet_orig: nn.Module,
    te_cur: nn.Module,
    te_raw: nn.Module,
    scheduler: DDIMScheduler,
    *,
    emb_0: torch.Tensor,
    emb_p: torch.Tensor,
    word_ids: torch.Tensor,
    ret_ids: torch.Tensor,
    z_T_erase: torch.Tensor,
    z_T_retain: torch.Tensor,
    stop_index: int,
    t_ddpm: torch.Tensor,
    erase_w: float = 1.0,
    retain_image_w: float = 1.0,
    retain_text_w: float = 1.0,
    retain_batch_img: int = 1,
    negative_guidance: float = 1.0,
    start_guidance: float = 3.0,
) -> torch.Tensor:
    """Literal reference of SAGE combined erase + similarity graph + top-k retain loss."""
    n_rollout = min(len(scheduler.timesteps), stop_index + 2)  # till_T rule: the loop breaks after index + 1 == till
    with torch.no_grad():
        raw_out = te_raw(input_ids=ret_ids)
        raw_tok, raw_pool = raw_out[0], raw_out[1]

    now_out = te_cur(input_ids=ret_ids)
    now_tok, now_pool = now_out[0], now_out[1]

    loss_ret_sim = F.mse_loss(
        reference_sim_score(raw_pool, raw_pool),
        reference_sim_score(now_pool, now_pool),
    )

    with torch.no_grad():
        z_e = partial_ddim_rollout(
            unet_cur, scheduler, z_T_erase, emb_0, emb_p, n_rollout, guidance_scale=start_guidance
        )
        z_ein = scheduler.scale_model_input(z_e, t_ddpm)
        e_0 = unet_orig(z_ein, t_ddpm, encoder_hidden_states=emb_0).sample
        e_p = unet_orig(z_ein, t_ddpm, encoder_hidden_states=emb_p).sample
        tgt = e_0 - negative_guidance * (e_p - e_0)

    emb_n = te_cur(input_ids=word_ids)[0]
    e_n = unet_cur(z_ein, t_ddpm, encoder_hidden_states=emb_n).sample
    loss_erase = F.mse_loss(e_n.float(), tgt.float())

    cross_diag = torch.diag(reference_sim_score(raw_pool.detach(), now_pool.detach()))
    _, idx = torch.topk(cross_diag, min(retain_batch_img, ret_ids.shape[0]), largest=False)
    with torch.no_grad():
        z_r = partial_ddim_rollout(
            unet_cur,
            scheduler,
            z_T_retain[: len(idx)],
            emb_0.repeat(len(idx), 1, 1),
            raw_tok[idx],
            n_rollout,
            guidance_scale=start_guidance,
        )
        z_rin = scheduler.scale_model_input(z_r, t_ddpm)
        ret_orig = unet_orig(z_rin, t_ddpm, encoder_hidden_states=raw_tok[idx]).sample
    ret_now = unet_cur(z_rin, t_ddpm, encoder_hidden_states=now_tok[idx]).sample
    loss_ret_img = F.mse_loss(ret_now.float(), ret_orig.float())

    return erase_w * loss_erase + retain_image_w * loss_ret_img + retain_text_w * loss_ret_sim
