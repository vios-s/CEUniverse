# MIT License — Copyright (c) 2026 CEUniverse authors
"""LECO: Low-rank adaptation for Erasing COncepts from diffusion models.

Community project without a paper (no arXiv id): https://github.com/p1atdev/LECO
@a93cb46db4929afc8c424e37595a9787625e8204, licence Apache-2.0 (LICENSE file). Ported from ``train_lora.py`` (SD 1.x/2.x),
``train_lora_xl.py`` (SDXL), ``lora.py`` (``LoRANetwork``/``LoRAModule``), ``prompt_util.py`` (``PromptSettings``,
``PromptEmbedsPair``), ``train_util.py`` (``predict_noise``, ``predict_noise_xl``, ``diffusion``, ``get_add_time_ids``),
``model_util.py`` (``create_noise_scheduler``) and the defaults of ``examples/config.yaml`` + ``examples/prompts.yaml``.

ESD-style objective: a LoRA on every Linear/Conv2d inside the UNet's ``Transformer2DModel`` blocks is trained so that
``eps_lora(x_t, target) -> eps(x_t, neutral) -/+ guidance_scale * (eps(x_t, positive) - eps(x_t, unconditional))``,
with ``x_t`` from a partial DDIM rollout (CFG 3) of the LoRA model itself.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import Backbone, TextCond, unet_inputs
from ceu.methods.spm import find_spm_target_modules
from ceu.ops.lora import attach_peft_lora, extract_peft_lora_artifacts, merge_and_unload_peft_lora
from ceu.ops.params import snapshot_parameters_cpu, summarize_parameter_edits
from ceu.ops.targets import cfg_combine
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": False, "anchor": True}


class HParams(BaseModel):
    """``examples/config.yaml`` (network/train) and ``examples/prompts.yaml`` (per-prompt settings)."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(default=4, ge=1)
    alpha: float = Field(default=1.0, ge=0.0)  # 0 means alpha = rank, as in LoRAModule
    iterations: int = Field(default=500, ge=1)
    lr: float = Field(default=1e-4, gt=0.0)
    max_denoising_steps: int = Field(default=50, ge=2)
    action: Literal["erase", "enhance"] = "erase"
    guidance_scale: float = 1.0
    resolution: int = Field(default=512, ge=8)
    batch_size: int = Field(default=2, ge=1)
    rollout_guidance_scale: float = 3.0  # hard-coded ``guidance_scale=3`` in train_lora.py


def leco_scheduler(prediction_type: str) -> DDIMScheduler:
    """``create_noise_scheduler("ddim")``: fixed SD betas and diffusers defaults, not the checkpoint's scheduler config."""
    return DDIMScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        num_train_timesteps=1000,
        clip_sample=False,
        prediction_type=prediction_type,
    )


def predict_noise(
    unet: nn.Module, scheduler: Any, t: torch.Tensor, latents: torch.Tensor, uncond: TextCond, cond: TextCond, scale: float
) -> torch.Tensor:
    """``predict_noise`` / ``predict_noise_xl``. Upstream's XL version computes ``rescale_noise_cfg`` but returns the
    unrescaled prediction, so no rescale here for either model."""
    x = scheduler.scale_model_input(torch.cat([latents, latents]), t)
    eps_u, eps_c = unet(x, t, **unet_inputs(uncond, cond)).sample.chunk(2)
    return cfg_combine(eps_u, eps_c, scale)


def leco_loss(
    target: torch.Tensor,
    positive: torch.Tensor,
    unconditional: torch.Tensor,
    neutral: torch.Tensor,
    guidance_scale: float,
    action: Literal["erase", "enhance"],
) -> torch.Tensor:
    """``PromptEmbedsPair._erase`` / ``_enhance`` (MSE, computed in float32 as upstream does on CPU)."""
    sign = -1.0 if action == "erase" else 1.0
    goal = neutral.float() + sign * guidance_scale * (positive.float() - unconditional.float())
    return F.mse_loss(target.float(), goal)


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    t0 = time.perf_counter()
    dev = backbone.device
    gen = torch.Generator(device=dev).manual_seed(spec.seed)
    base_snapshot = snapshot_parameters_cpu(backbone)

    # network type "lierla", training_method "full" (the only upstream methods that select layers: lora.py filters
    # "attn1"/"attn2" on the Transformer2DModel's own path, which never contains them).
    targets = find_spm_target_modules(backbone.unet)
    alpha = hp.rank if hp.alpha == 0 else hp.alpha
    if alpha != int(alpha):
        raise ValueError("alpha must be a whole number (PEFT adapter config stores it as int)")
    # PEFT's default init (kaiming_uniform(a=sqrt(5)) down, zeros up) and scale alpha/rank match LoRAModule.
    unet = attach_peft_lora(backbone.unet, targets, rank=hp.rank, lora_alpha=int(alpha))
    unet.to(dev)
    params = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=hp.lr)  # lr_scheduler "constant" (ConstantLR factor=1) is a no-op
    scheduler = leco_scheduler(backbone.scheduler.config.get("prediction_type", "epsilon"))

    neutral = spec.single_anchor()  # upstream "neutral"; "unconditional" stays ""
    with torch.no_grad():
        cache: dict[str, TextCond] = {p: backbone.encode([p]) for p in {"", neutral, *spec.erase}}
        if backbone.family == "sdxl_unet":  # get_add_time_ids(resolution, resolution), no dynamic crops
            for c in cache.values():
                c.extras["time_ids"] = backbone.time_ids(1, hp.resolution)
    rep = lambda c: c.map(lambda x: x.repeat_interleave(hp.batch_size, dim=0))  # noqa: E731
    pairs = [(rep(cache[e]), rep(cache[e]), rep(cache[""]), rep(cache[neutral])) for e in spec.erase]
    in_ch = int(backbone.unet.config.in_channels)
    lat = hp.resolution // 8
    losses: list[float] = []
    logger.info("LECO | concepts=%s neutral=%r modules=%d iters=%d", spec.erase, neutral, len(targets), hp.iterations)

    unet.train()
    for _ in range(hp.iterations):
        optimizer.zero_grad(set_to_none=True)
        target, positive, uncond, neut = pairs[int(torch.randint(0, len(pairs), (1,), generator=gen, device=dev))]
        with torch.no_grad():
            scheduler.set_timesteps(hp.max_denoising_steps, device=dev)
            k = int(torch.randint(1, hp.max_denoising_steps, (1,), generator=gen, device=dev))
            latents = torch.randn((hp.batch_size, in_ch, lat, lat), generator=gen, device=dev, dtype=backbone.dtype)
            latents = latents * scheduler.init_noise_sigma
            for t in scheduler.timesteps[:k]:  # with network: LoRA on
                eps = predict_noise(unet, scheduler, t, latents, uncond, target, hp.rollout_guidance_scale)
                latents = scheduler.step(eps, t, latents).prev_sample
            scheduler.set_timesteps(1000, device=dev)
            t = scheduler.timesteps[int(k * 1000 / hp.max_denoising_steps)]
            with unet.disable_adapter():  # outside ``with network:`` the multiplier is 0
                pos_eps, neu_eps, unc_eps = (
                    predict_noise(unet, scheduler, t, latents, uncond, c, 1.0) for c in (positive, neut, uncond)
                )
        tgt_eps = predict_noise(unet, scheduler, t, latents, uncond, target, 1.0)
        loss = leco_loss(tgt_eps, pos_eps, unc_eps, neu_eps, hp.guidance_scale, hp.action)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

    unet.eval()
    lora_sd, lora_cfg = extract_peft_lora_artifacts(unet)
    backbone.unet, edited = merge_and_unload_peft_lora(unet, base_snapshot, prefix="unet.")
    return {
        "edited": edited,
        "lora_state_dict": lora_sd,
        "lora_config": lora_cfg,
        "metrics": {
            "n_target_modules": len(targets),
            "loss_initial": losses[0],
            "loss_final": losses[-1],
            "wall_s": round(time.perf_counter() - t0, 4),
            **summarize_parameter_edits(base_snapshot, backbone, edited),
        },
    }
