# Adapted from ANT (Li et al., ACM MM 2025; upstream https://github.com/lileyang1210/ANT).
# NOTICE: Portions of ANT are associated with NTU non-commercial research restrictions.
# Strictly isolated in src/ceu/methods_nc/ away from MIT-licensed CEUniverse core modules.
"""ANT: Auto-Steering Denoising Trajectories to Sidestep Unwanted Concepts."""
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
from ceu.ops.params import (
    TrainParamSelector,
    clone_frozen_unet,
    configure_trainable_params,
    snapshot_parameters_cpu,
    summarize_parameter_edits,
)
from ceu.ops.targets import cfg_combine
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching ANT (``erase-eval/train_methods/train_ant.py``)."""

    selector: TrainParamSelector = "full"
    iterations: int = Field(default=250, ge=1)
    lr: float = Field(default=5e-4, gt=0.0)
    ddim_steps: int = Field(default=50, ge=2)
    before_step: int = Field(default=7, ge=1)
    alpha_1: float = Field(default=1.0, ge=0.0)
    alpha_2: float = Field(default=0.5, ge=0.0)
    start_guidance: float = 3.0
    negative_guidance: float = 1.0
    rollout_cfg: bool = False
    detach_uncond_reg: bool = False
    mask_top_ratio: float | None = Field(default=None, gt=0.0, le=1.0)
    mask_warmup_steps: int = Field(default=4, ge=1)
    resolution: int | None = Field(default=None, ge=8)


@torch.no_grad()
def ant_rollout_until(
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
    """Roll out DDIM for ``until`` steps from ``start_code``."""
    scheduler.set_timesteps(ddim_steps, device=start_code.device)
    z = start_code
    for idx in range(min(until, len(scheduler.timesteps))):
        t = scheduler.timesteps[idx]
        if rollout_cfg and uncond_emb is not None:
            z_in = scheduler.scale_model_input(torch.cat([z, z], dim=0), t)
            pred = unet(z_in, t, encoder_hidden_states=torch.cat([uncond_emb, cond_emb], dim=0)).sample
            eps_u, eps_c = pred.chunk(2, dim=0)
            eps = cfg_combine(eps_u, eps_c, guidance_scale)
        else:
            z_in = scheduler.scale_model_input(z, t)
            eps = unet(z_in, t, encoder_hidden_states=cond_emb).sample
        z = scheduler.step(eps, t, z).prev_sample
    return z


def compute_ant_losses(
    *,
    e_n_plus: torch.Tensor,
    e_n_minus: torch.Tensor,
    e_n0_plus: torch.Tensor,
    e_n0_minus: torch.Tensor,
    e_0_plus: torch.Tensor,
    e_0_minus: torch.Tensor,
    e_p_plus: torch.Tensor,
    e_p_minus: torch.Tensor,
    negative_guidance: float,
    alpha_1: float,
    alpha_2: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute ANT early/late split trajectory loss ``loss_3 + alpha_2*loss_4 + alpha_1*(loss_1 + alpha_2*loss_2)``."""
    loss_1 = F.mse_loss(e_n_plus, e_0_plus + negative_guidance * (e_p_plus - e_0_plus))
    loss_3 = F.mse_loss(e_n_minus, e_0_minus - negative_guidance * (e_p_minus - e_0_minus))
    loss_2 = F.mse_loss(e_0_plus, e_n0_plus)
    loss_4 = F.mse_loss(e_0_minus, e_n0_minus)
    total = loss_3 + float(alpha_2) * loss_4 + float(alpha_1) * (loss_1 + float(alpha_2) * loss_2)
    return total, {
        "loss_1_early": float(loss_1.detach().item()),
        "loss_2_reg_early": float(loss_2.detach().item()),
        "loss_3_late": float(loss_3.detach().item()),
        "loss_4_reg_late": float(loss_4.detach().item()),
        "total": float(total.detach().item()),
    }


def _latent_hw(backbone: Backbone, resolution: int | None) -> tuple[int, int]:
    if resolution is not None:
        s = resolution // 8
        return s, s
    s = int(getattr(backbone.unet.config, "sample_size", 64))
    return s, s


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Execute ANT early-late auto-steering trajectory unlearning."""
    if not spec.erase:
        raise ValueError("ANT requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)
    gen = torch.Generator(device=backbone.device).manual_seed(spec.seed)

    base_snapshot_cpu = snapshot_parameters_cpu(backbone)
    orig_unet = clone_frozen_unet(backbone)
    trainable_names, trainable_params = configure_trainable_params(backbone, hp.selector)
    if not trainable_params:
        raise RuntimeError(f"ANT selector {hp.selector!r} matched zero UNet parameters.")

    optimizer = torch.optim.Adam(trainable_params, lr=hp.lr)
    scheduler = DDIMScheduler.from_config(backbone.scheduler.config)
    num_train_steps = int(getattr(scheduler.config, "num_train_timesteps", 1000))
    lat_h, lat_w = _latent_hw(backbone, hp.resolution)
    in_channels = int(getattr(backbone.unet.config, "in_channels", 4))

    split_step = max(1, min(hp.before_step, hp.ddim_steps - 1))

    if isinstance(spec.anchor, str):
        anchor_str = spec.anchor
    elif spec.anchor:
        anchor_str = spec.anchor[0]
    else:
        anchor_str = ""

    with torch.no_grad():
        emb_0 = backbone.encode([anchor_str]).tokens
        emb_map = {w: backbone.encode([w]).tokens for w in spec.erase}

    def _one_loss() -> tuple[torch.Tensor, dict[str, float]]:
        word = spec.erase[int(torch.randint(0, len(spec.erase), (1,), generator=gen, device=backbone.device).item())]
        emb_p = emb_map[word]
        emb_n = emb_p

        t_enc_plus = int(torch.randint(0, split_step, (1,), generator=gen, device=backbone.device).item())
        t_enc_minus = int(
            torch.randint(split_step, hp.ddim_steps, (1,), generator=gen, device=backbone.device).item()
        )
        og_p0 = round((t_enc_plus / float(hp.ddim_steps)) * num_train_steps)
        og_p1 = min(num_train_steps, max(og_p0 + 1, round(((t_enc_plus + 1) / float(hp.ddim_steps)) * num_train_steps)))
        og_m0 = round((t_enc_minus / float(hp.ddim_steps)) * num_train_steps)
        og_m1 = min(num_train_steps, max(og_m0 + 1, round(((t_enc_minus + 1) / float(hp.ddim_steps)) * num_train_steps)))

        t_ddpm_plus = torch.randint(og_p0, og_p1, (1,), generator=gen, device=backbone.device)
        t_ddpm_minus = torch.randint(og_m0, og_m1, (1,), generator=gen, device=backbone.device)
        start_code = torch.randn((1, in_channels, lat_h, lat_w), generator=gen, device=backbone.device, dtype=backbone.dtype)

        with torch.no_grad():
            z_plus = ant_rollout_until(
                backbone.unet,
                scheduler,
                start_code,
                emb_p,
                emb_0 if hp.rollout_cfg else None,
                until=t_enc_plus,
                ddim_steps=hp.ddim_steps,
                guidance_scale=hp.start_guidance,
                rollout_cfg=hp.rollout_cfg,
            )
            z_minus = ant_rollout_until(
                backbone.unet,
                scheduler,
                start_code,
                emb_p,
                emb_0 if hp.rollout_cfg else None,
                until=t_enc_minus,
                ddim_steps=hp.ddim_steps,
                guidance_scale=hp.start_guidance,
                rollout_cfg=hp.rollout_cfg,
            )
            e_0_plus = orig_unet(z_plus, t_ddpm_plus, encoder_hidden_states=emb_0).sample
            e_0_minus = orig_unet(z_minus, t_ddpm_minus, encoder_hidden_states=emb_0).sample
            e_p_plus = orig_unet(z_plus, t_ddpm_plus, encoder_hidden_states=emb_p).sample
            e_p_minus = orig_unet(z_minus, t_ddpm_minus, encoder_hidden_states=emb_p).sample

        if hp.detach_uncond_reg:
            with torch.no_grad():
                e_n0_plus = backbone.unet(z_plus, t_ddpm_plus, encoder_hidden_states=emb_0).sample
                e_n0_minus = backbone.unet(z_minus, t_ddpm_minus, encoder_hidden_states=emb_0).sample
        else:
            e_n0_plus = backbone.unet(z_plus, t_ddpm_plus, encoder_hidden_states=emb_0).sample
            e_n0_minus = backbone.unet(z_minus, t_ddpm_minus, encoder_hidden_states=emb_0).sample

        e_n_plus = backbone.unet(z_plus, t_ddpm_plus, encoder_hidden_states=emb_n).sample
        e_n_minus = backbone.unet(z_minus, t_ddpm_minus, encoder_hidden_states=emb_n).sample

        return compute_ant_losses(
            e_n_plus=e_n_plus,
            e_n_minus=e_n_minus,
            e_n0_plus=e_n0_plus,
            e_n0_minus=e_n0_minus,
            e_0_plus=e_0_plus,
            e_0_minus=e_0_minus,
            e_p_plus=e_p_plus,
            e_p_minus=e_p_minus,
            negative_guidance=hp.negative_guidance,
            alpha_1=hp.alpha_1,
            alpha_2=hp.alpha_2,
        )

    # Optional in-memory saliency mask discovery (replaces two-run disk gradient/*.pt)
    mask_dict: dict[str, torch.Tensor] | None = None
    backbone.unet.train()
    if hp.mask_top_ratio is not None:
        grad_accum = {n: torch.zeros_like(p.data) for n, p in zip(trainable_names, trainable_params)}
        for _ in range(hp.mask_warmup_steps):
            optimizer.zero_grad(set_to_none=True)
            loss_m, _ = _one_loss()
            loss_m.backward()
            for n, p in zip(trainable_names, trainable_params):
                if p.grad is not None:
                    grad_accum[n] += p.grad.detach().abs()
        all_vals = torch.cat([g.reshape(-1) for g in grad_accum.values()])
        q_idx = max(0, min(all_vals.numel() - 1, int((1.0 - hp.mask_top_ratio) * all_vals.numel())))
        thresh = torch.kthvalue(all_vals, q_idx + 1).values
        mask_dict = {n: (g >= thresh).to(dtype=trainable_params[0].dtype) for n, g in grad_accum.items()}

    loss_history: list[float] = []
    logger.info(
        "ANT start | concepts=%s selector=%s split=%d/%d iters=%d detach_uncond=%s",
        spec.erase,
        hp.selector,
        split_step,
        hp.ddim_steps,
        hp.iterations,
        hp.detach_uncond_reg,
    )

    for _step in range(hp.iterations):
        optimizer.zero_grad(set_to_none=True)
        loss, metrics_step = _one_loss()
        loss.backward()
        if mask_dict is not None:
            for n, p in zip(trainable_names, trainable_params):
                if p.grad is not None:
                    p.grad.mul_(mask_dict[n])
        optimizer.step()
        loss_history.append(metrics_step["total"])

    backbone.unet.eval()
    edited_keys = list(trainable_names)
    edit_stats = summarize_parameter_edits(base_snapshot_cpu, backbone, edited_keys)
    wall_s = time.perf_counter() - t0

    return {
        "edited": edited_keys,
        "metrics": {
            "n_edited_tensors": len(edited_keys),
            "split_step": split_step,
            "masked": mask_dict is not None,
            "loss_initial": loss_history[0],
            "loss_final": loss_history[-1],
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
