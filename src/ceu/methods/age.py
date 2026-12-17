# MIT License — Copyright (c) 2026 CEUniverse authors
"""AGE (Concept Unlearning in Diffusion Models via Adaptive Guided Erasure).

Clean-room reimplementation of AGE (Bui et al., ICLR 2025; upstream
``erase-eval/train_methods/train_age.py``) onto ``SDUNetBackbone`` with
top-k sparse Gumbel-Softmax surrogate selection and dynamic anchor replacement.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any, Literal

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, Field

from ceu.backbones.base import Backbone
from ceu.methods.eap import (
    build_candidate_pool,
    project_x0_from_eps,
    rollout_steps,
    select_eap_preserve_set,
)
from ceu.ops.params import (
    TrainParamSelector,
    clone_frozen_unet,
    configure_trainable_params,
    snapshot_parameters_cpu,
    summarize_parameter_edits,
)
from ceu.ops.targets import cfg_combine, negative_guidance_target
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": False,
}


class HParams(BaseModel):
    """Hyperparameters matching AGE (``train_age.py`` & ``utils.py``)."""

    selector: TrainParamSelector = "xattn"
    iterations: int = Field(default=1000, ge=1)
    pgd_num_steps: int = Field(default=2, ge=1)
    lr: float = Field(default=1e-5, gt=0.0)
    gumbel_lr: float = Field(default=1e-3, gt=0.0)
    gumbel_temp: float = Field(default=2.0, gt=0.0)
    gumbel_hard: int = Field(default=0, ge=0, le=1)
    gumbel_topk: int = Field(default=5, ge=1)
    gumbel_k_closest: int = Field(default=1000, ge=1)
    gumbel_num_centers: int = Field(default=100, ge=0)
    sim_metric: Literal["l2", "cosine"] = "l2"
    ignore_special_tokens: bool = True
    max_vocab_scan: int = Field(default=5000, ge=16)
    ddim_steps: int = Field(default=50, ge=2)
    start_guidance: float = 3.0
    rollout_cfg: bool = True
    negative_guidance: float = 1.0
    age_lambda: float = Field(default=1.0, ge=0.0)
    resolution: int | None = Field(default=None, ge=8)
    alpha_bar_source: Literal["ddpm", "ddim_idx"] = "ddim_idx"


def age_gumbel_softmax(
    logits: torch.Tensor,
    *,
    temperature: float,
    hard: int = 0,
    topk: int = 5,
    generator: torch.Generator | None = None,
    eps: float = 1e-10,
) -> torch.Tensor:
    """Top-k sparse Gumbel-Softmax (``hard=0``) or straight-through hard (``hard=1``)."""
    u = torch.rand(logits.shape, generator=generator, device=logits.device, dtype=logits.dtype)
    gumbel = -torch.log(-torch.log(u + eps) + eps)
    y = F.softmax((logits + gumbel) / float(temperature), dim=-1)
    if hard == 1:
        y_hard = torch.zeros_like(y)
        y_hard.scatter_(-1, torch.argmax(y, dim=-1, keepdim=True), 1.0)
        return (y_hard - y).detach() + y

    k_eff = min(max(1, int(topk)), y.shape[-1])
    top_k_vals, _ = torch.topk(y, k_eff, dim=-1)
    mask = y >= top_k_vals[..., -1:]
    y = y * mask.to(y.dtype)
    return y / y.sum(dim=-1, keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def age_rollout_until(
    unet: torch.nn.Module,
    scheduler: DDIMScheduler,
    start_code: torch.Tensor,
    cond_emb: torch.Tensor,
    uncond_emb: torch.Tensor | None,
    *,
    until: int,
    ddim_steps: int,
    guidance_scale: float,
    rollout_cfg: bool = False,
) -> torch.Tensor:
    """Partial DDIM rollout for AGE (conditional-only by default, matching ``train_age.py``)."""
    scheduler.set_timesteps(ddim_steps, device=start_code.device)
    z = start_code
    for step_idx in range(min(until, len(scheduler.timesteps))):
        t = scheduler.timesteps[step_idx]
        if rollout_cfg and uncond_emb is not None:
            z_in = scheduler.scale_model_input(torch.cat([z, z], dim=0), t)
            enc = torch.cat([uncond_emb, cond_emb], dim=0)
            pred = unet(z_in, t, encoder_hidden_states=enc).sample
            eps_u, eps_c = pred.chunk(2, dim=0)
            eps = cfg_combine(eps_u, eps_c, guidance_scale)
        else:
            z_in = scheduler.scale_model_input(z, t)
            eps = unet(z_in, t, encoder_hidden_states=cond_emb).sample
        z = scheduler.step(eps, t, z).prev_sample
    return z


def compute_age_step_losses(
    *,
    x0_e_student: torch.Tensor,
    x0_t_student: torch.Tensor,
    x0_0_orig: torch.Tensor,
    x0_e_orig: torch.Tensor,
    x0_t_orig: torch.Tensor,
    negative_guidance: float,
    age_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute AGE primal UNet loss and dual surrogate maximization objective."""
    target_neg = negative_guidance_target(x0_0_orig, x0_e_orig, negative_guidance)
    primal_loss = F.mse_loss(x0_e_student, target_neg) + float(age_lambda) * F.mse_loss(
        x0_t_student, x0_t_orig
    )
    dual_loss = -F.mse_loss(x0_e_student, x0_0_orig) - float(age_lambda) * F.mse_loss(
        x0_t_student, x0_t_orig
    )
    return primal_loss, dual_loss


def _latent_hw(backbone: Backbone, resolution: int | None) -> tuple[int, int]:
    if resolution is not None:
        s = resolution // 8
        return s, s
    s = int(getattr(backbone.unet.config, "sample_size", 64))
    return s, s


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Execute AGE alternating UNet erasure + sparse Gumbel surrogate optimization."""
    if not spec.erase:
        raise ValueError("AGE requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)
    gen = torch.Generator(device=backbone.device).manual_seed(spec.seed)

    base_snapshot_cpu = snapshot_parameters_cpu(backbone)
    orig_unet = clone_frozen_unet(backbone)
    trainable_names, trainable_params = configure_trainable_params(backbone, hp.selector)
    if not trainable_params:
        raise RuntimeError(f"AGE selector {hp.selector!r} matched zero UNet parameters.")

    opt_unet = torch.optim.Adam(trainable_params, lr=hp.lr)
    scheduler = DDIMScheduler.from_config(backbone.scheduler.config)

    candidate_pool = build_candidate_pool(
        backbone,
        preserve=spec.preserve,
        ignore_special_tokens=hp.ignore_special_tokens,
        max_vocab_scan=hp.max_vocab_scan,
    )

    with torch.no_grad():
        emb_uncond = backbone.encode([""]).tokens
        emb_erase = {w: backbone.encode([w]).tokens for w in spec.erase}

    weight_pi_dict: dict[str, torch.Tensor] = {}
    preserved_matrix_dict: dict[str, torch.Tensor] = {}
    preserved_words_dict: dict[str, list[str]] = {}
    for w in spec.erase:
        words_w, pmat_w = select_eap_preserve_set(
            backbone,
            w,
            candidate_pool,
            k_closest=hp.gumbel_k_closest,
            num_centers=hp.gumbel_num_centers,
            sim_metric=hp.sim_metric,
        )
        preserved_words_dict[w] = words_w
        preserved_matrix_dict[w] = pmat_w.to(backbone.device)
        pi_w = torch.full(
            (1, len(words_w)),
            1.0 / float(max(1, len(words_w))),
            device=backbone.device,
            dtype=emb_uncond.dtype,
            requires_grad=True,
        )
        weight_pi_dict[w] = pi_w

    opt_pi = torch.optim.Adam(list(weight_pi_dict.values()), lr=hp.gumbel_lr)

    lat_h, lat_w = _latent_hw(backbone, hp.resolution)
    in_channels = int(getattr(backbone.unet.config, "in_channels", 4))
    num_train_steps = int(getattr(scheduler.config, "num_train_timesteps", 1000))
    total_steps = hp.pgd_num_steps * hp.iterations
    emb_shape = emb_uncond.shape

    primal_losses: list[float] = []
    dual_losses: list[float] = []

    logger.info(
        "AGE start | concepts=%s selector=%s topk=%d loop_steps=%d",
        spec.erase,
        hp.selector,
        hp.gumbel_topk,
        total_steps,
    )

    backbone.unet.train()
    for step in range(total_steps):
        word = spec.erase[int(torch.randint(0, len(spec.erase), (1,), generator=gen, device=backbone.device).item())]
        emb_c_e = emb_erase[word]

        opt_unet.zero_grad(set_to_none=True)
        opt_pi.zero_grad(set_to_none=True)

        weights = age_gumbel_softmax(
            weight_pi_dict[word],
            temperature=hp.gumbel_temp,
            hard=hp.gumbel_hard,
            topk=hp.gumbel_topk,
            generator=gen,
        )
        emb_c_t = torch.matmul(weights, preserved_matrix_dict[word]).reshape(emb_shape)
        emb_0 = emb_c_t.clone().detach()

        t_enc = int(torch.randint(0, hp.ddim_steps, (1,), generator=gen, device=backbone.device).item())
        og_low = round((t_enc / float(hp.ddim_steps)) * num_train_steps)
        og_high = min(num_train_steps, max(og_low + 1, round(((t_enc + 1) / float(hp.ddim_steps)) * num_train_steps)))
        t_ddpm = torch.randint(og_low, og_high, (1,), generator=gen, device=backbone.device)

        start_code = torch.randn((1, in_channels, lat_h, lat_w), generator=gen, device=backbone.device, dtype=backbone.dtype)
        with torch.no_grad():
            z_c_e = age_rollout_until(
                backbone.unet,
                scheduler,
                start_code,
                emb_c_e,
                emb_uncond if hp.rollout_cfg else None,
                until=rollout_steps(t_enc, hp.ddim_steps),
                ddim_steps=hp.ddim_steps,
                guidance_scale=hp.start_guidance,
                rollout_cfg=hp.rollout_cfg,
            )
            z_c_t = age_rollout_until(
                backbone.unet,
                scheduler,
                start_code,
                emb_c_t,
                emb_uncond if hp.rollout_cfg else None,
                until=rollout_steps(t_enc, hp.ddim_steps),
                ddim_steps=hp.ddim_steps,
                guidance_scale=hp.start_guidance,
                rollout_cfg=hp.rollout_cfg,
            )
            eps_0_org = orig_unet(z_c_e, t_ddpm, encoder_hidden_states=emb_0).sample
            eps_e_org = orig_unet(z_c_e, t_ddpm, encoder_hidden_states=emb_c_e).sample
            eps_t_org = orig_unet(z_c_t, t_ddpm, encoder_hidden_states=emb_c_t).sample

        eps_e = backbone.unet(z_c_e, t_ddpm, encoder_hidden_states=emb_c_e).sample
        eps_t = backbone.unet(z_c_t, t_ddpm, encoder_hidden_states=emb_c_t).sample

        if hp.alpha_bar_source == "ddim_idx":
            ab_idx = int(scheduler.timesteps[hp.ddim_steps - 1 - t_enc])
        else:
            ab_idx = min(int(t_ddpm.item()), len(scheduler.alphas_cumprod) - 1)
        alpha_bar = scheduler.alphas_cumprod[ab_idx]

        x0_e_stu = project_x0_from_eps(z_c_e, eps_e, alpha_bar)
        x0_t_stu = project_x0_from_eps(z_c_t, eps_t, alpha_bar)
        x0_e_org = project_x0_from_eps(z_c_e, eps_e_org, alpha_bar)
        x0_0_org = project_x0_from_eps(z_c_e, eps_0_org, alpha_bar)
        x0_t_org = project_x0_from_eps(z_c_t, eps_t_org, alpha_bar)

        primal_loss, dual_loss = compute_age_step_losses(
            x0_e_student=x0_e_stu,
            x0_t_student=x0_t_stu,
            x0_0_orig=x0_0_org,
            x0_e_orig=x0_e_org,
            x0_t_orig=x0_t_org,
            negative_guidance=hp.negative_guidance,
            age_lambda=hp.age_lambda,
        )

        if step % hp.pgd_num_steps == 0:
            primal_loss.backward()
            opt_unet.step()
            primal_losses.append(float(primal_loss.detach().item()))
        else:
            dual_loss.backward()
            opt_pi.step()
            dual_losses.append(float(dual_loss.detach().item()))

    backbone.unet.eval()
    edited_keys = list(trainable_names)
    edit_stats = summarize_parameter_edits(base_snapshot_cpu, backbone, edited_keys)
    wall_s = time.perf_counter() - t0

    return {
        "edited": edited_keys,
        "metrics": {
            "n_edited_tensors": len(edited_keys),
            "n_preserve_centers": int(sum(len(v) for v in preserved_words_dict.values())),
            "primal_loss_initial": primal_losses[0] if primal_losses else 0.0,
            "primal_loss_final": primal_losses[-1] if primal_losses else 0.0,
            "dual_loss_final": dual_losses[-1] if dual_losses else 0.0,
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
