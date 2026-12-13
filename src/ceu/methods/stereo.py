# MIT License — Copyright (c) 2026 CEUniverse authors
"""STEREO (Search Thoroughly Enough, Robustly Erase Once).

Clean-room reimplementation of STEREO (Srivatsa et al., CVPR 2025; upstream
``erase-eval/train_methods/train_stereo.py``) with APG (Adaptive Projected
Guidance), in-memory Concept Inversion adversarial discovery (no tokenizer
vocab mutation or disk saves), fixing upstream duplicate-kwarg ``SyntaxError``.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, Field

from ceu.backbones.base import Backbone
from ceu.methods.eap import sample_until_step
from ceu.ops.params import (
    TrainParamSelector,
    configure_trainable_params,
    snapshot_parameters_cpu,
    summarize_parameter_edits,
)
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching STEREO (``train_stereo.py`` & ``utils.py``)."""

    selector: TrainParamSelector = "noxattn"
    n_ste_iters: int = Field(default=4, ge=1)
    ste_steps: int = Field(default=50, ge=1)
    ci_steps: int = Field(default=40, ge=1)
    reo_steps: int = Field(default=200, ge=1)
    ste_lr: float = Field(default=5e-6, gt=0.0)
    ci_lr: float = Field(default=5e-3, gt=0.0)
    reo_lr: float = Field(default=2e-5, gt=0.0)
    negative_guidance: float = 1.0
    compositional_guidance_scale: float = 2.0
    apg_eta: float = 1.0
    apg_norm_threshold: float = Field(default=0.0, ge=0.0)
    ddim_steps: int = Field(default=50, ge=2)
    start_guidance: float = 3.0
    num_of_adv_concepts: int = Field(default=4, ge=0)
    initializer_prompt: str = "object"
    generic_prompt: str = "a photo of a"
    resolution: int | None = Field(default=None, ge=8)


def project_parallel_orthogonal(v0: torch.Tensor, v1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose ``v0`` into parallel and orthogonal components relative to ``v1`` in float64."""
    dtype = v0.dtype
    v0_64 = v0.to(torch.float64)
    v1_n = F.normalize(v1.to(torch.float64), dim=[-1, -2, -3])
    v0_parallel = (v0_64 * v1_n).sum(dim=[-1, -2, -3], keepdim=True) * v1_n
    v0_orthogonal = v0_64 - v0_parallel
    return v0_parallel.to(dtype), v0_orthogonal.to(dtype)


def normalized_guidance(
    pred_cond: torch.Tensor,
    pred_uncond: torch.Tensor,
    guidance_scale: float,
    *,
    eta: float = 1.0,
    norm_threshold: float = 0.0,
) -> torch.Tensor:
    """APG negative-guidance formulation (``train_stereo.py:48-70``)."""
    diff = pred_cond - pred_uncond
    if norm_threshold > 0:
        diff_norm = diff.norm(p=2, dim=[-1, -2, -3], keepdim=True).clamp_min(1e-12)
        scale_factor = torch.minimum(torch.ones_like(diff_norm), float(norm_threshold) / diff_norm)
        diff = diff * scale_factor
    diff_par, diff_orth = project_parallel_orthogonal(diff, pred_cond)
    norm_upd = diff_orth + float(eta) * diff_par
    return pred_cond - (float(guidance_scale) - 1.0) * norm_upd


def normalized_compositional_guidance(
    pred_conds: list[torch.Tensor],
    pred_uncond: torch.Tensor,
    guidance_scales: list[float],
    *,
    eta: float = 1.0,
    norm_threshold: float = 0.0,
) -> torch.Tensor:
    """APG compositional guidance balancing multiple negative and anchor terms."""
    pos_upd = torch.zeros_like(pred_uncond)
    neg_upd = torch.zeros_like(pred_uncond)
    pos_cnt = 0
    neg_cnt = 0
    for pred_c, gs in zip(pred_conds, guidance_scales):
        diff = pred_c - pred_uncond
        if norm_threshold > 0:
            diff_norm = diff.norm(p=2, dim=[-1, -2, -3], keepdim=True).clamp_min(1e-12)
            diff = diff * torch.minimum(torch.ones_like(diff_norm), float(norm_threshold) / diff_norm)
        diff_par, diff_orth = project_parallel_orthogonal(diff, pred_c)
        upd = diff_orth + float(eta) * diff_par
        if gs > 0:
            pos_upd = pos_upd + (float(gs) - 1.0) * upd
            pos_cnt += 1
        else:
            neg_upd = neg_upd + (float(gs) - 1.0) * upd
            neg_cnt += 1
    if pos_cnt > 0:
        pos_upd = pos_upd / float(pos_cnt)
    if neg_cnt > 0:
        neg_upd = neg_upd / float(neg_cnt)
    return pred_uncond + pos_upd + neg_upd


def _latent_hw(backbone: Backbone, resolution: int | None) -> tuple[int, int]:
    if resolution is not None:
        s = resolution // 8
        return s, s
    s = int(getattr(backbone.unet.config, "sample_size", 64))
    return s, s


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Execute STEREO 2-stage (STE adversarial discovery + REO compositional unlearning)."""
    if not spec.erase:
        raise ValueError("STEREO requires at least one concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)
    gen = torch.Generator(device=backbone.device).manual_seed(spec.seed)

    base_snapshot_cpu = snapshot_parameters_cpu(backbone)
    scheduler = DDIMScheduler.from_config(backbone.scheduler.config)
    num_train_steps = int(getattr(scheduler.config, "num_train_timesteps", 1000))
    lat_h, lat_w = _latent_hw(backbone, hp.resolution)
    in_channels = int(getattr(backbone.unet.config, "in_channels", 4))

    anchor_str = spec.anchor if isinstance(spec.anchor, str) else (spec.anchor[0] if spec.anchor else "")
    with torch.no_grad():
        emb_0 = backbone.encode([anchor_str]).tokens
        base_erase_embs = [backbone.encode([w]).tokens for w in spec.erase]
        preserve_list = list(spec.preserve) if spec.preserve else ["a photo of a tree", "a landscape painting"]
        anchor_embs = [backbone.encode([p]).tokens for p in preserve_list]

    # Exemplar latents per base erase concept for Stage 1 CI recovery
    tpl_prompt = f"{hp.generic_prompt} {hp.initializer_prompt}".strip()
    with torch.no_grad():
        tpl_tok, tpl_ids, tpl_att = backbone.token_embeddings([tpl_prompt])
        tpl_tok = tpl_tok.detach()
        init_tok_emb, _ids_i, _att_i = backbone.token_embeddings([hp.initializer_prompt])
        init_vec = init_tok_emb[:, 1:2, :].detach().clone()

    # Stage 1 (STE): iterative erase -> in-memory Concept Inversion adversarial attack
    discovered_adv_embs: list[torch.Tensor] = []
    current_neg_embs = list(base_erase_embs)
    ste_trainable_names, ste_trainable_params = configure_trainable_params(backbone, hp.selector)
    opt_ste = torch.optim.AdamW(ste_trainable_params, lr=hp.ste_lr)

    # Target exemplar noise predictions from original base UNet
    with torch.no_grad():
        ex_latents = torch.randn((1, in_channels, lat_h, lat_w), generator=gen, device=backbone.device, dtype=backbone.dtype)
        ex_noise = torch.randn(ex_latents.shape, generator=gen, device=backbone.device, dtype=backbone.dtype)

    for ste_iter in range(hp.n_ste_iters):
        backbone.unet.train()
        for _ in range(hp.ste_steps):
            opt_ste.zero_grad(set_to_none=True)
            pos_emb = current_neg_embs[int(torch.randint(0, len(current_neg_embs), (1,), generator=gen, device=backbone.device).item())]
            t_idx = int(torch.randint(1, max(2, hp.ddim_steps - 1), (1,), generator=gen, device=backbone.device).item())
            scheduler.set_timesteps(hp.ddim_steps, device=backbone.device)
            noise_s = torch.randn((1, in_channels, lat_h, lat_w), generator=gen, device=backbone.device, dtype=backbone.dtype) * scheduler.init_noise_sigma
            with torch.no_grad():
                z_s = sample_until_step(
                    backbone.unet,
                    scheduler,
                    noise_s,
                    emb_0,
                    pos_emb,
                    until=t_idx,
                    ddim_steps=hp.ddim_steps,
                    guidance_scale=hp.start_guidance,
                )
                scheduler.set_timesteps(num_train_steps, device=backbone.device)
                t_step = scheduler.timesteps[min(int(t_idx / float(hp.ddim_steps) * num_train_steps), num_train_steps - 1)]
                pos_l = backbone.unet(z_s, t_step, encoder_hidden_states=pos_emb).sample
                neu_l = backbone.unet(z_s, t_step, encoder_hidden_states=emb_0).sample

            neg_l = backbone.unet(z_s, t_step, encoder_hidden_states=pos_emb).sample
            target_apg = normalized_guidance(
                pos_l,
                neu_l,
                hp.negative_guidance,
                eta=hp.apg_eta,
                norm_threshold=hp.apg_norm_threshold,
            )
            loss_ste = F.mse_loss(neg_l, target_apg)
            loss_ste.backward()
            opt_ste.step()

        # Concept Inversion on modified UNet to discover adversarial embedding
        backbone.unet.eval()
        for p in ste_trainable_params:
            p.requires_grad_(False)
        adv_tok = torch.nn.Parameter(init_vec.clone())
        opt_ci = torch.optim.AdamW([adv_tok], lr=hp.ci_lr)
        slot = min(max(1, tpl_tok.shape[1] - 2), len(hp.generic_prompt.split()) + 1)
        for _ in range(hp.ci_steps):
            opt_ci.zero_grad(set_to_none=True)
            mod_tok = torch.cat([tpl_tok[:, :slot, :], adv_tok, tpl_tok[:, slot + 1 :, :]], dim=1)
            cond_ci = backbone.encode_from_embeddings(mod_tok, tpl_ids, tpl_att).tokens
            noise_ci = torch.randn(ex_latents.shape, generator=gen, device=backbone.device, dtype=backbone.dtype)
            t_ci = torch.randint(0, num_train_steps, (1,), generator=gen, device=backbone.device)
            noisy = backbone._ddpm_scheduler.add_noise(ex_latents, noise_ci, t_ci)
            pred_ci = backbone.unet(noisy, t_ci, encoder_hidden_states=cond_ci).sample
            loss_ci = F.mse_loss(pred_ci, noise_ci)
            loss_ci.backward()
            opt_ci.step()

        with torch.no_grad():
            mod_tok = torch.cat([tpl_tok[:, :slot, :], adv_tok.detach(), tpl_tok[:, slot + 1 :, :]], dim=1)
            found_emb = backbone.encode_from_embeddings(mod_tok, tpl_ids, tpl_att).tokens.detach()
        discovered_adv_embs.append(found_emb)
        current_neg_embs = [found_emb]

        for p in ste_trainable_params:
            p.requires_grad_(True)
        logger.debug("STEREO STE iter %d/%d discovered adv embedding", ste_iter + 1, hp.n_ste_iters)

    # Restore clean base UNet before Stage 2 (Robustly Erase Once)
    with torch.no_grad():
        for full_k, param in backbone.parameters("all").items():
            param.copy_(base_snapshot_cpu[full_k].to(device=param.device, dtype=param.dtype))

    trainable_names, trainable_params = configure_trainable_params(backbone, hp.selector)
    opt_reo = torch.optim.AdamW(trainable_params, lr=hp.reo_lr)

    all_erase_embs = list(base_erase_embs)
    if hp.num_of_adv_concepts > 0:
        all_erase_embs.extend(discovered_adv_embs[: hp.num_of_adv_concepts])

    neg_scales = [-float(hp.compositional_guidance_scale)] * len(all_erase_embs)
    pos_scales = [float(hp.compositional_guidance_scale)] * len(anchor_embs)
    combined_scales = neg_scales + pos_scales

    reo_losses: list[float] = []
    backbone.unet.train()
    logger.info(
        "STEREO REO stage | erase_embs=%d (adv=%d) anchor_embs=%d steps=%d",
        len(all_erase_embs),
        len(all_erase_embs) - len(base_erase_embs),
        len(anchor_embs),
        hp.reo_steps,
    )

    for _step in range(hp.reo_steps):
        opt_reo.zero_grad(set_to_none=True)
        t_idx = int(torch.randint(1, max(2, hp.ddim_steps - 1), (1,), generator=gen, device=backbone.device).item())
        e_idx = int(torch.randint(0, len(all_erase_embs), (1,), generator=gen, device=backbone.device).item())
        target_emb = all_erase_embs[e_idx]

        scheduler.set_timesteps(hp.ddim_steps, device=backbone.device)
        noise_r = torch.randn((1, in_channels, lat_h, lat_w), generator=gen, device=backbone.device, dtype=backbone.dtype) * scheduler.init_noise_sigma
        with torch.no_grad():
            z_r = sample_until_step(
                backbone.unet,
                scheduler,
                noise_r,
                emb_0,
                target_emb,
                until=t_idx,
                ddim_steps=hp.ddim_steps,
                guidance_scale=hp.start_guidance,
            )
            scheduler.set_timesteps(num_train_steps, device=backbone.device)
            t_step = scheduler.timesteps[min(int(t_idx / float(hp.ddim_steps) * num_train_steps), num_train_steps - 1)]
            neu_l = backbone.unet(z_r, t_step, encoder_hidden_states=emb_0).sample
            cond_preds = [
                backbone.unet(z_r, t_step, encoder_hidden_states=e_item).sample
                for e_item in (all_erase_embs + anchor_embs)
            ]
            comp_target = normalized_compositional_guidance(
                cond_preds,
                neu_l,
                combined_scales,
                eta=hp.apg_eta,
                norm_threshold=hp.apg_norm_threshold,
            )

        neg_l = backbone.unet(z_r, t_step, encoder_hidden_states=target_emb).sample
        loss_reo = F.mse_loss(neg_l, comp_target)
        loss_reo.backward()
        opt_reo.step()
        reo_losses.append(float(loss_reo.detach().item()))

    backbone.unet.eval()
    edited_keys = list(trainable_names)
    edit_stats = summarize_parameter_edits(base_snapshot_cpu, backbone, edited_keys)
    wall_s = time.perf_counter() - t0

    return {
        "edited": edited_keys,
        "metrics": {
            "n_edited_tensors": len(edited_keys),
            "n_discovered_adv": len(discovered_adv_embs),
            "reo_loss_initial": reo_losses[0],
            "reo_loss_final": reo_losses[-1],
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
