# MIT License — Copyright (c) 2026 CEUniverse authors
# Clean-room implementation of Ablating Concepts in Text-to-Image Diffusion Models
# (Kumari et al., ICCV 2023, arXiv:2303.13516).
"""Concept Ablation (AC): model-based and noise-based unlearning with spatial mask weighting."""
from __future__ import annotations

import logging
import random
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, ConfigDict, Field

from ceu.ops.params import (
    TrainParamSelector,
    configure_trainable_params,
    snapshot_parameters_cpu,
    summarize_parameter_edits,
)
from ceu.ops.targets import cfg_combine, make_esd_ddim_scheduler
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": False, "preserve": False, "anchor": True}

_OBJECT_TEMPLATES: tuple[str, ...] = (
    "a photo of {concept}",
    "a close-up image of {concept}",
    "a crisp photograph featuring {concept}",
    "an oil painting of {concept}",
    "a digital illustration of {concept}",
    "a studio shot of {concept}",
)

_STYLE_PREFIXES: tuple[str, ...] = (
    "{scene}, in the style of {target}",
    "in {target}'s style, {scene}",
    "a painting by {target} depicting {scene}",
)

_STYLE_SCENES: tuple[str, ...] = (
    "a quiet landscape",
    "a starry night over a town",
    "a sunlit cafe street",
    "a vase of flowers on a wooden table",
    "a portrait by a window",
    "a bridge over a calm river",
)


class HParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    selector: TrainParamSelector = "xattn"
    concept_type: Literal["object", "style", "general"] = "object"
    loss_type: Literal["model_based", "noise_based"] = "model_based"
    steps: int = Field(default=200, ge=1)
    batch_size: int = Field(default=4, ge=1)
    lr: float = Field(default=2e-6, gt=0.0)
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = Field(default=1e-2, ge=0.0)
    max_grad_norm: float = Field(default=1.0, ge=0.0)
    num_anchor_samples: int = Field(default=16, ge=1)
    anchor_ddim_steps: int = Field(default=50, ge=1)
    guidance_scale: float = 6.0
    use_scale_crop_mask: bool = True
    scale_min: float = Field(default=0.8, gt=0.0)
    scale_max: float = Field(default=1.4, gt=0.0)
    prior_loss_weight: float = Field(default=0.0, ge=0.0)


def _resolve_anchor_str(spec: RunSpec, concept_type: str) -> str:
    raw = spec.anchor if isinstance(spec.anchor, str) else (spec.anchor[0] if spec.anchor else "")
    if raw.strip():
        return raw.strip()
    if concept_type == "style":
        return "a painting"
    if concept_type == "object":
        return "an object"
    return ""


def build_ac_prompt_pairs(
    erase_concept: str, anchor_concept: str, concept_type: Literal["object", "style", "general"]
) -> list[tuple[str, str]]:
    """Construct paired (target_prompt, anchor_prompt) strings for Concept Ablation."""
    if concept_type == "object":
        return [
            (tpl.format(concept=erase_concept), tpl.format(concept=anchor_concept))
            for tpl in _OBJECT_TEMPLATES
        ]
    if concept_type == "style":
        pairs: list[tuple[str, str]] = []
        for scene in _STYLE_SCENES:
            for fmt in _STYLE_PREFIXES:
                pairs.append((fmt.format(scene=scene, target=erase_concept), scene))
        return pairs
    if concept_type == "general":
        return [(erase_concept, anchor_concept)]
    raise ValueError(f"unknown concept_type: {concept_type!r}")


def augment_latent_with_mask(
    z0: torch.Tensor, scale_factor: float, rng: random.Random
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale latent [C, H, W] and crop or paste into [C, H, W] alongside a valid-region spatial mask [1, H, W]."""
    _, h, w = z0.shape
    h_s = max(1, round(h * scale_factor))
    w_s = max(1, round(w * scale_factor))
    if h_s == h and w_s == w:
        return z0, torch.ones((1, h, w), device=z0.device, dtype=torch.float32)

    resized = F.interpolate(
        z0.unsqueeze(0), size=(h_s, w_s), mode="bilinear", align_corners=False
    ).squeeze(0)
    if h_s >= h and w_s >= w:
        top = rng.randint(0, h_s - h)
        left = rng.randint(0, w_s - w)
        cropped = resized[:, top : top + h, left : left + w]
        return cropped, torch.ones((1, h, w), device=z0.device, dtype=torch.float32)

    canvas = torch.zeros_like(z0)
    mask = torch.zeros((1, h, w), device=z0.device, dtype=torch.float32)
    ch, cw = min(h_s, h), min(w_s, w)
    src = resized[:, :ch, :cw]
    top = rng.randint(0, h - ch)
    left = rng.randint(0, w - cw)
    canvas[:, top : top + ch, left : left + cw] = src
    mask[:, top : top + ch, left : left + cw] = 1.0
    return canvas, mask


@torch.no_grad()
def _sample_anchor_latent_bank(
    backbone: Any,
    anchor_prompts: list[str],
    *,
    num_samples: int,
    ddim_steps: int,
    guidance_scale: float,
    seed: int,
) -> tuple[torch.Tensor, list[int]]:
    ddim: DDIMScheduler = make_esd_ddim_scheduler(
        backbone.scheduler.config, ddim_steps, backbone.device
    )
    in_c = int(backbone.unet.config.in_channels)
    sp = int(backbone.unet.config.sample_size)

    unique_prompts = sorted(set(anchor_prompts) | {""})
    cond_cache = {p: backbone.encode([p], grad=False).tokens.detach() for p in unique_prompts}
    uncond = cond_cache[""]

    gen = torch.Generator("cpu").manual_seed(seed)
    bank: list[torch.Tensor] = []
    prompt_indices: list[int] = []
    was_training = backbone.unet.training
    backbone.unet.eval()
    try:
        for i in range(num_samples):
            p_idx = i % len(anchor_prompts)
            cond = cond_cache[anchor_prompts[p_idx]]
            cond_pair = torch.cat([uncond, cond], dim=0)
            latents = (
                torch.randn((1, in_c, sp, sp), generator=gen, dtype=backbone.dtype).to(
                    backbone.device
                )
                * float(ddim.init_noise_sigma)
            )
            for ts in ddim.timesteps:
                lat_in = ddim.scale_model_input(latents.repeat(2, 1, 1, 1), ts)
                u_out, c_out = backbone.unet(lat_in, ts, encoder_hidden_states=cond_pair).sample.chunk(2)
                pred = cfg_combine(u_out, c_out, guidance_scale)
                latents = ddim.step(pred, ts, latents, eta=0.0).prev_sample
            bank.append(latents.squeeze(0).detach())
            prompt_indices.append(p_idx)
    finally:
        backbone.unet.train(was_training)
    return torch.stack(bank, dim=0), prompt_indices


def ac_train_step(
    student: nn.Module,
    scheduler: Any,
    *,
    z0_batch: torch.Tensor,
    mask_batch: torch.Tensor,
    noise: torch.Tensor,
    timesteps: torch.Tensor,
    target_tokens: torch.Tensor,
    anchor_tokens: torch.Tensor,
    loss_type: Literal["model_based", "noise_based"] = "model_based",
    prior_loss_weight: float = 0.0,
) -> torch.Tensor:
    """Compute a single masked Concept Ablation step loss."""
    noisy_latents = scheduler.add_noise(z0_batch, noise, timesteps)
    pred_target = student(noisy_latents, timesteps, encoder_hidden_states=target_tokens).sample

    if loss_type == "model_based":
        with torch.no_grad():
            target = student(noisy_latents, timesteps, encoder_hidden_states=anchor_tokens).sample
    elif loss_type == "noise_based":
        target = noise
    else:
        raise ValueError(f"unknown loss_type: {loss_type!r}")

    elem_mse = F.mse_loss(pred_target.float(), target.detach().float(), reduction="none")
    mask_1ch = mask_batch.to(device=elem_mse.device, dtype=torch.float32)
    denom = mask_1ch.sum(dim=(1, 2, 3)).clamp_min(1.0)
    loss = ((elem_mse * mask_1ch).sum(dim=(1, 2, 3)) / denom).mean()

    if prior_loss_weight > 0.0:
        pred_anchor = student(noisy_latents, timesteps, encoder_hidden_states=anchor_tokens).sample
        prior_mse = F.mse_loss(pred_anchor.float(), noise.float(), reduction="none")
        loss = loss + float(prior_loss_weight) * (
            (prior_mse * mask_1ch).sum(dim=(1, 2, 3)) / denom
        ).mean()
    return loss


def run(
    backbone: Any,
    spec: RunSpec,
    hp: HParams,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Run Concept Ablation (AC) fine-tuning on backbone.unet."""
    anchor_str = _resolve_anchor_str(spec, hp.concept_type)
    pairs = build_ac_prompt_pairs(spec.erase[0], anchor_str, hp.concept_type)
    unique_anchors = [anchor_p for _, anchor_p in pairs]

    z0_bank, bank_pair_indices = _sample_anchor_latent_bank(
        backbone,
        unique_anchors,
        num_samples=hp.num_anchor_samples,
        ddim_steps=hp.anchor_ddim_steps,
        guidance_scale=hp.guidance_scale,
        seed=spec.seed,
    )

    selected_names, trainable_params = configure_trainable_params(backbone, hp.selector)
    before_cpu = snapshot_parameters_cpu(backbone)

    all_pair_prompts = sorted({p for pair in pairs for p in pair})
    cond_cache = {p: backbone.encode([p], grad=False).tokens.detach().squeeze(0) for p in all_pair_prompts}

    optimizer = torch.optim.Adam(
        trainable_params, lr=hp.lr, betas=hp.betas, weight_decay=hp.weight_decay
    )
    rng = random.Random(spec.seed + 1)
    torch_gen = torch.Generator("cpu").manual_seed(spec.seed + 1)
    num_train_timesteps = int(getattr(backbone.scheduler.config, "num_train_timesteps", 1000))

    losses: list[float] = []
    for step_idx in range(hp.steps):
        chosen = [rng.randrange(hp.num_anchor_samples) for _ in range(hp.batch_size)]
        z0_list: list[torch.Tensor] = []
        mask_list: list[torch.Tensor] = []
        target_list: list[torch.Tensor] = []
        anchor_list: list[torch.Tensor] = []

        for bank_idx in chosen:
            pair_idx = bank_pair_indices[bank_idx]
            target_p, anchor_p = pairs[pair_idx]
            z0_item = z0_bank[bank_idx]
            if hp.use_scale_crop_mask:
                scale = rng.uniform(min(hp.scale_min, hp.scale_max), max(hp.scale_min, hp.scale_max))
                z0_aug, mask_item = augment_latent_with_mask(z0_item, scale, rng)
            else:
                z0_aug = z0_item
                mask_item = torch.ones((1, z0_item.shape[1], z0_item.shape[2]), device=z0_item.device)
            z0_list.append(z0_aug)
            mask_list.append(mask_item)
            target_list.append(cond_cache[target_p])
            anchor_list.append(cond_cache[anchor_p])

        z0_batch = torch.stack(z0_list, dim=0)
        mask_batch = torch.stack(mask_list, dim=0)
        target_tokens = torch.stack(target_list, dim=0)
        anchor_tokens = torch.stack(anchor_list, dim=0)

        noise = torch.randn(z0_batch.shape, generator=torch_gen, dtype=z0_batch.dtype).to(backbone.device)
        timesteps = torch.randint(
            0, num_train_timesteps, (hp.batch_size,), generator=torch_gen
        ).to(device=backbone.device, dtype=torch.long)

        loss = ac_train_step(
            backbone.unet,
            backbone._ddpm_scheduler,
            z0_batch=z0_batch,
            mask_batch=mask_batch,
            noise=noise,
            timesteps=timesteps,
            target_tokens=target_tokens,
            anchor_tokens=anchor_tokens,
            loss_type=hp.loss_type,
            prior_loss_weight=hp.prior_loss_weight,
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if hp.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, hp.max_grad_norm)
        optimizer.step()

        loss_f = float(loss.detach().item())
        losses.append(loss_f)
        if step_idx == 0 or (step_idx + 1) % max(1, hp.steps // 10) == 0 or step_idx + 1 == hp.steps:
            logger.info("step=%d/%d loss=%.6f", step_idx + 1, hp.steps, loss_f)

    edit_stats = summarize_parameter_edits(before_cpu, backbone, selected_names)
    backbone.unet.eval()
    return {
        "edited": selected_names,
        "metrics": {
            "loss_initial": losses[0],
            "loss_final": losses[-1],
            "loss_mean": sum(losses) / len(losses),
            **edit_stats,
        },
    }
