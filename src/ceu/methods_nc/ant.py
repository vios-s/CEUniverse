# Adapted from ANT (Li et al., ACM MM 2025; upstream https://github.com/lileyang1210/ANT).
# NOTICE: Portions of ANT are associated with NTU non-commercial research restrictions.
# Strictly isolated in src/ceu/methods_nc/ away from MIT-licensed CEUniverse core modules.
"""ANT: Auto-Steering Denoising Trajectories to Sidestep Unwanted Concepts."""
from __future__ import annotations

import logging
import time
from typing import Any, Literal

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import Backbone
from ceu.methods.eap import rollout_steps
from ceu.ops.params import (
    TrainParamSelector,
    clone_frozen_unet,
    configure_trainable_params,
    load_released_weights,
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
    """Defaults of the authors' nudity run (``lileyang1210/ANT``: Single/configs, train_ant_single.py, generate_mask.py).

    Their single-concept script and their paper disagree on two points, so both are switches:
    ``preserve_phase`` (script: keep the last ``before_step`` steps; paper Eq. 3: keep the first ones) and
    ``mask_keep`` (script: train the weights with the smallest gradients; paper Eq. 4: the largest).
    """

    model_config = ConfigDict(extra="forbid")

    selector: TrainParamSelector = "full"
    iterations: int = Field(default=250, ge=1)
    lr: float = Field(default=5e-4, gt=0.0)
    ddim_steps: int = Field(default=50, ge=2)
    before_step: int = Field(default=7, ge=1)
    alpha_1: float = Field(default=1.0, ge=0.0)
    alpha_2: float = Field(default=0.5, ge=0.0)
    start_guidance: float = 3.0
    negative_guidance: float = 1.0
    rollout_cfg: bool = True
    detach_uncond_reg: bool = True
    preserve_phase: Literal["late", "early"] = "late"
    mask_ratio: float | None = Field(default=0.5, gt=0.0, le=1.0)  # share of each tensor that a map keeps; None: no mask
    mask_keep: Literal["smallest", "largest"] = "smallest"
    mask_prompts: list[str] = Field(default_factory=list)  # one map per prompt and seed; empty: the erase concepts
    mask_seeds: list[int] = Field(default=[24, 42, 98, 403, 3407], min_length=1)
    mask_iterations: int = Field(default=10, ge=1)
    mask_lr: float = Field(default=1e-2, gt=0.0)
    resolution: int | None = Field(default=None, ge=8)
    # The authors' released UNet. If set, it is loaded as is: nothing is trained and erase, anchor and preserve have
    # no effect.
    pretrained_path: str | None = None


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
    """Compute the ANT split trajectory loss ``loss_3 + alpha_2*loss_4 + alpha_1*(loss_1 + alpha_2*loss_2)``."""
    loss_1 = F.mse_loss(e_n_plus, e_0_plus + negative_guidance * (e_p_plus - e_0_plus))
    loss_3 = F.mse_loss(e_n_minus, e_0_minus - negative_guidance * (e_p_minus - e_0_minus))
    loss_2 = F.mse_loss(e_0_plus, e_n0_plus)
    loss_4 = F.mse_loss(e_0_minus, e_n0_minus)
    total = loss_3 + float(alpha_2) * loss_4 + float(alpha_1) * (loss_1 + float(alpha_2) * loss_2)
    return total, {
        "loss_1_keep": float(loss_1.detach().item()),
        "loss_2_reg_keep": float(loss_2.detach().item()),
        "loss_3_erase": float(loss_3.detach().item()),
        "loss_4_reg_erase": float(loss_4.detach().item()),
        "total": float(total.detach().item()),
    }


def gradient_mask(grad: torch.Tensor, ratio: float, keep: str) -> torch.Tensor:
    """Mark the share ``ratio`` of a tensor with the smallest (or largest) summed gradients."""
    order = grad.abs().flatten().argsort(descending=keep == "largest")
    mask = torch.zeros_like(order, dtype=torch.bool)
    mask[order[: int(order.numel() * ratio)]] = True
    return mask.view_as(grad)


def _latent_hw(backbone: Backbone, resolution: int | None) -> tuple[int, int]:
    if resolution is not None:
        s = resolution // 8
        return s, s
    s = int(getattr(backbone.unet.config, "sample_size", 64))
    return s, s


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Execute ANT early-late auto-steering trajectory unlearning."""
    if hp.pretrained_path is not None:
        return load_released_weights(backbone, backbone.unet, hp.pretrained_path, "unet")
    if not spec.erase:
        raise ValueError("ANT requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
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
        mask_prompts = hp.mask_prompts or list(spec.erase)
        emb_map = {w: backbone.encode([w]).tokens for w in (*spec.erase, *mask_prompts)}

    def _one_loss(words: list[str], gen: torch.Generator) -> tuple[torch.Tensor, dict[str, float]]:
        # A single concept draws nothing, so the random numbers follow the authors' order.
        word = words[0] if len(words) == 1 else words[
            int(torch.randint(0, len(words), (1,), generator=gen, device=backbone.device).item())
        ]
        emb_p = emb_map[word]
        emb_n = emb_p

        t_enc_plus = int(torch.randint(0, split_step, (1,), generator=gen, device=backbone.device).item())
        t_enc_minus = int(
            torch.randint(split_step, hp.ddim_steps, (1,), generator=gen, device=backbone.device).item()
        )
        if hp.preserve_phase == "early":  # count from the noise end instead
            t_enc_plus, t_enc_minus = hp.ddim_steps - 1 - t_enc_plus, hp.ddim_steps - 1 - t_enc_minus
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
                until=rollout_steps(t_enc_plus, hp.ddim_steps),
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
                until=rollout_steps(t_enc_minus, hp.ddim_steps),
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

    # Gradient maps from short runs that start from the original weights; a weight must pass in every map.
    mask_dict: dict[str, torch.Tensor] | None = None
    mask_share = 1.0
    backbone.unet.train()
    if hp.mask_ratio is not None:
        mask_dict = {n: torch.ones_like(p, dtype=torch.bool) for n, p in zip(trainable_names, trainable_params)}
        for seed in hp.mask_seeds:
            for word in mask_prompts:
                map_gen = torch.Generator(device=backbone.device).manual_seed(seed)
                map_opt = torch.optim.Adam(trainable_params, lr=hp.mask_lr)
                grads = [torch.zeros_like(p) for p in trainable_params]
                for _ in range(hp.mask_iterations):
                    map_opt.zero_grad(set_to_none=True)
                    _one_loss([word], map_gen)[0].backward()
                    for g, p in zip(grads, trainable_params):
                        if p.grad is not None:
                            g += p.grad
                    map_opt.step()
                for n, g in zip(trainable_names, grads):
                    mask_dict[n] &= gradient_mask(g, hp.mask_ratio, hp.mask_keep)
                del map_opt, grads
                backbone.unet.load_state_dict(orig_unet.state_dict())
        optimizer.zero_grad(set_to_none=True)
        mask_share = sum(int(m.sum()) for m in mask_dict.values()) / sum(m.numel() for m in mask_dict.values())
        if mask_share == 0.0:
            raise RuntimeError("The ANT masks have no weight in common; use fewer mask prompts or seeds.")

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
        loss, metrics_step = _one_loss(spec.erase, gen)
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
            "mask_share": round(mask_share, 6),
            "loss_initial": loss_history[0],
            "loss_final": loss_history[-1],
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
