# MIT License — Copyright (c) 2026 CEUniverse authors
"""SPM (One-dimensional Adapter / Semi-Permeable Membrane) concept erasure.

Reimplemented cleanly from the SPM formulation (Lyu et al., CVPR 2024; upstream
``erase-eval/train_methods/train_spm.py`` & ``utils_spm.py``) onto ``SDUNetBackbone``
and PEFT LoRA without ``bitsandbytes``, ``xformers``, or GPU-only calls.
"""
from __future__ import annotations

import logging
import math
import random
import time
from dataclasses import replace
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler, PNDMScheduler
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import rescale_noise_cfg
from pydantic import BaseModel, Field

from ceu.backbones.base import Backbone, TextCond, unet_inputs
from ceu.ops.lora import (
    attach_peft_lora,
    extract_peft_lora_artifacts,
    merge_and_unload_peft_lora,
)
from ceu.ops.params import snapshot_parameters_cpu, summarize_parameter_edits
from ceu.ops.targets import cfg_combine
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching SPM (``train_spm.py``) with clean CPU/GPU defaults."""

    rank: int = Field(default=1, ge=1)
    alpha: float = Field(default=1.0, ge=0.0)
    action: Literal["erase", "erase_with_la"] = "erase_with_la"
    lr: float = Field(default=1e-4, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    iterations: int = Field(default=3000, ge=1)
    lr_warmup_steps: int = Field(default=500, ge=0)
    lr_scheduler_num_cycles: int = Field(default=3, ge=1)
    max_grad_norm: float = Field(default=0.0, ge=0.0)
    max_denoising_steps: int = Field(default=30, ge=2)
    resolution: int | None = Field(default=None, ge=8)
    batch_size: int = Field(default=1, ge=1)
    rollout_guidance_scale: float = 3.0
    train_guidance_scale: float = 1.0
    negative_guidance: float = 1.0
    la_strength: float = Field(default=1000.0, ge=0.0)
    sampling_batch_size: int = Field(default=4, ge=1)
    max_rejection_tries: int = Field(default=256, ge=1)
    scheduler_kind: Literal["pndm", "ddim"] = "ddim"
    init_lora_weights: bool | str = True


def find_spm_target_modules(unet: nn.Module) -> list[str]:
    """Return full module paths for Linear/Conv2d children inside Transformer2DModel blocks."""
    targets: list[str] = []
    seen: set[str] = set()
    for mod_name, mod in unet.named_modules():
        if mod.__class__.__name__ == "Transformer2DModel":
            for child_name, child in mod.named_modules():
                if isinstance(child, (nn.Linear, nn.Conv2d)):
                    full = f"{mod_name}.{child_name}" if child_name else mod_name
                    if full not in seen:
                        seen.add(full)
                        targets.append(full)
    if not targets:
        raise RuntimeError("No Transformer2DModel Linear/Conv2d modules found for SPM.")
    return targets


def _make_scheduler(backbone: Backbone, kind: Literal["pndm", "ddim"]):
    cfg = backbone.scheduler.config
    if kind == "pndm":
        return PNDMScheduler.from_config(cfg)
    return DDIMScheduler.from_config(cfg)


def _cosine_with_restarts_lr_lambda(
    step: int,
    *,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: int,
) -> float:
    if step < num_warmup_steps:
        return float(step) / float(max(1, num_warmup_steps))
    progress = float(step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    if progress >= 1.0:
        return 0.0
    return max(
        0.0,
        0.5 * (1.0 + math.cos(math.pi * ((float(num_cycles) * progress) % 1.0))),
    )


def _predict_noise_cfg(
    unet: nn.Module,
    scheduler: Any,
    timestep: torch.Tensor | int,
    latents: torch.Tensor,
    uncond_emb: torch.Tensor | TextCond,
    cond_emb: torch.Tensor | TextCond,
    guidance_scale: float,
) -> torch.Tensor:
    latent_in = torch.cat([latents, latents], dim=0)
    latent_in = scheduler.scale_model_input(latent_in, timestep)
    enc = unet_inputs(uncond_emb, cond_emb)
    eps_u, eps_c = unet(latent_in, timestep, **enc).sample.chunk(2, dim=0)
    eps = cfg_combine(eps_u, eps_c, guidance_scale)
    if "added_cond_kwargs" in enc:  # SDXL, as in the authors' predict_noise_xl
        eps = rescale_noise_cfg(eps, eps_c, guidance_rescale=0.7)
    return eps


def sample_la_anchors(
    target_tokens: torch.Tensor,
    uncond_tokens: torch.Tensor,
    sampling_batch_size: int,
    *,
    generator: torch.Generator | None = None,
    max_tries: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rejection-sample Facilitated-Transport anchors (acceptance ``p = 1 - cos``)."""
    target_norm = target_tokens.reshape(-1).norm(p=2)
    target_flat = target_tokens.reshape(-1)
    samples: list[torch.Tensor] = []
    for _ in range(sampling_batch_size):
        chosen = None
        for _try in range(max_tries):
            noise = torch.randn(
                target_tokens.shape,
                generator=generator,
                device=target_tokens.device,
                dtype=target_tokens.dtype,
            )
            noise_norm = noise.reshape(-1).norm(p=2).clamp_min(1e-12)
            noise_unit = noise / noise_norm
            sim = F.cosine_similarity(target_flat, noise_unit.reshape(-1), dim=-1)
            accept_p = float((1.0 - sim).item())
            u_val = float(
                torch.rand((), generator=generator, device=target_tokens.device).item()
            )
            if u_val < accept_p:
                chosen = noise_unit
                break
        if chosen is None:
            chosen = noise_unit  # fallback if all rejections occurred
        scale = float(torch.rand((), generator=generator, device=target_tokens.device).item()) * 0.4 + 0.8
        samples.append(scale * chosen * target_norm)
    # As in the authors' code, every other row is the empty prompt, so it is anchored too.
    rows = torch.cat([x for s in samples for x in (uncond_tokens, s)], dim=0)
    anchor_uncond, anchor_cond = rows.chunk(2)
    return anchor_uncond, anchor_cond


def compute_spm_loss(
    *,
    target_latents: torch.Tensor,
    positive_latents: torch.Tensor,
    neutral_latents: torch.Tensor,
    negative_guidance: float,
    action: Literal["erase", "erase_with_la"],
    la_strength: float,
    anchor_latents: torch.Tensor | None = None,
    anchor_latents_ori: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute SPM erasure + optional Latent Anchoring loss."""
    guided_neg = neutral_latents - negative_guidance * (positive_latents - neutral_latents)
    erase_loss = F.mse_loss(target_latents, guided_neg)
    if action == "erase_with_la":
        if anchor_latents is None or anchor_latents_ori is None:
            raise ValueError("anchor_latents and anchor_latents_ori required for erase_with_la.")
        anchoring_loss = F.mse_loss(anchor_latents, anchor_latents_ori)
        total = erase_loss + float(la_strength) * anchoring_loss
        return total, {
            "erase": float(erase_loss.detach().item()),
            "anchoring": float(anchoring_loss.detach().item()),
            "total": float(total.detach().item()),
        }
    return erase_loss, {
        "erase": float(erase_loss.detach().item()),
        "anchoring": 0.0,
        "total": float(erase_loss.detach().item()),
    }


def _latent_hw(backbone: Backbone, resolution: int | None) -> tuple[int, int]:
    if resolution is not None:
        s = resolution // 8
        return s, s
    sample_size = int(getattr(backbone.unet.config, "sample_size", 64))
    return sample_size, sample_size


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Run SPM fine-tuning via PEFT LoRA on Transformer2DModel Linear/Conv2d layers."""
    if not spec.erase:
        raise ValueError("SPM requires at least one erase concept in spec.erase.")
    if hp.sampling_batch_size % hp.batch_size != 0:
        raise ValueError("sampling_batch_size must be divisible by batch_size.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)
    gen = torch.Generator(device=backbone.device).manual_seed(spec.seed)

    if backbone.family == "sdxl_unet":  # 1024-pixel training would not fit on one GPU otherwise
        backbone.unet.enable_gradient_checkpointing()
    target_modules = find_spm_target_modules(backbone.unet)
    base_snapshot_cpu = snapshot_parameters_cpu(backbone)

    # Effective alpha: SPM sets alpha = rank if alpha == 0
    alpha_eff = int(hp.rank if hp.alpha == 0 else max(1, round(hp.alpha)))
    peft_unet = attach_peft_lora(
        backbone.unet,
        target_modules,
        rank=hp.rank,
        lora_alpha=alpha_eff,
        lora_dropout=0.0,
        init_lora_weights=hp.init_lora_weights,
    )
    peft_unet.to(backbone.device)

    trainable_params = [p for p in peft_unet.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found after attaching SPM PEFT LoRA.")

    optimizer = torch.optim.AdamW(trainable_params, lr=hp.lr, weight_decay=hp.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _cosine_with_restarts_lr_lambda(
            s,
            num_warmup_steps=hp.lr_warmup_steps,
            num_training_steps=hp.iterations,
            num_cycles=hp.lr_scheduler_num_cycles,
        ),
    )

    scheduler = _make_scheduler(backbone, hp.scheduler_kind)
    if isinstance(spec.anchor, str):
        anchors_list = [spec.anchor] * len(spec.erase)
    elif len(spec.anchor) == 0:
        anchors_list = [""] * len(spec.erase)
    elif len(spec.anchor) == 1:
        anchors_list = list(spec.anchor) * len(spec.erase)
    else:
        anchors_list = list(spec.anchor)
    if len(anchors_list) != len(spec.erase):
        raise ValueError("spec.anchor must be empty, a string, length 1, or match len(spec.erase).")

    # Encode prompts upfront once (text encoder stays frozen)
    with torch.no_grad():
        uncond_tc: TextCond = backbone.encode([""])
        pair_embeds: list[tuple[TextCond, TextCond, TextCond, TextCond]] = []
        for erase_p, neutral_p in zip(spec.erase, anchors_list):
            t_emb = backbone.encode([erase_p])
            n_emb = uncond_tc if neutral_p == "" else backbone.encode([neutral_p])
            pair_embeds.append((t_emb, t_emb, n_emb, uncond_tc))
        if hp.resolution is not None and backbone.family == "sdxl_unet":
            for cond in {id(c): c for pair in pair_embeds for c in pair}.values():
                cond.extras["time_ids"] = backbone.time_ids(1, hp.resolution)

    lat_h, lat_w = _latent_hw(backbone, hp.resolution)
    in_channels = int(getattr(backbone.unet.config, "in_channels", 4))
    loss_history: list[float] = []

    logger.info(
        "SPM start | concepts=%s action=%s rank=%d alpha=%d target_modules=%d iters=%d",
        spec.erase,
        hp.action,
        hp.rank,
        alpha_eff,
        len(target_modules),
        hp.iterations,
    )

    peft_unet.train()
    for step in range(hp.iterations):
        optimizer.zero_grad(set_to_none=True)
        pair_idx = int(torch.randint(0, len(pair_embeds), (1,), generator=gen, device=backbone.device).item())
        emb_target, _, _, emb_uncond = pair_embeds[pair_idx]

        # Batch repeat if batch_size > 1
        emb_target_b, emb_pos_b, emb_neutral_b, emb_uncond_b = (
            c.map(lambda x: x.repeat_interleave(hp.batch_size, dim=0)) for c in pair_embeds[pair_idx]
        )

        with torch.no_grad():
            scheduler.set_timesteps(hp.max_denoising_steps, device=backbone.device)
            timesteps_to = int(
                torch.randint(1, hp.max_denoising_steps, (1,), generator=gen, device=backbone.device).item()
            )
            noise = torch.randn(
                (hp.batch_size, in_channels, lat_h, lat_w),
                generator=gen,
                device=backbone.device,
                dtype=backbone.dtype,
            )
            latents = noise * scheduler.init_noise_sigma
            for t in scheduler.timesteps[:timesteps_to]:
                eps = _predict_noise_cfg(
                    peft_unet,
                    scheduler,
                    t,
                    latents,
                    emb_uncond_b,
                    emb_target_b,
                    hp.rollout_guidance_scale,
                )
                latents = scheduler.step(eps, t, latents).prev_sample

            scheduler.set_timesteps(1000, device=backbone.device)
            idx_1000 = min(
                int(timesteps_to * 1000 / hp.max_denoising_steps),
                len(scheduler.timesteps) - 1,
            )
            current_t = scheduler.timesteps[idx_1000]

            with peft_unet.disable_adapter():
                positive_latents = _predict_noise_cfg(
                    peft_unet,
                    scheduler,
                    current_t,
                    latents,
                    emb_uncond_b,
                    emb_pos_b,
                    hp.train_guidance_scale,
                )
                neutral_latents = _predict_noise_cfg(
                    peft_unet,
                    scheduler,
                    current_t,
                    latents,
                    emb_uncond_b,
                    emb_neutral_b,
                    hp.train_guidance_scale,
                )

        target_latents = _predict_noise_cfg(
            peft_unet,
            scheduler,
            current_t,
            latents,
            emb_uncond_b,
            emb_target_b,
            hp.train_guidance_scale,
        )

        anchor_latents = None
        anchor_latents_ori = None
        if hp.action == "erase_with_la":
            anchor_uncond, anchor_cond = sample_la_anchors(
                emb_target.tokens,
                emb_uncond.tokens,
                hp.sampling_batch_size,
                generator=gen,
                max_tries=hp.max_rejection_tries,
            )
            if emb_target.pooled is not None:  # SDXL: the pooled embedding gets its own random anchors
                pooled = sample_la_anchors(
                    emb_target.pooled,
                    emb_uncond.pooled,
                    hp.sampling_batch_size,
                    generator=gen,
                    max_tries=hp.max_rejection_tries,
                )
                base = emb_target.map(lambda x: x.repeat_interleave(hp.sampling_batch_size, dim=0))
                anchor_uncond, anchor_cond = (
                    replace(base, tokens=t, pooled=p) for t, p in zip((anchor_uncond, anchor_cond), pooled)
                )
            repeat = hp.sampling_batch_size // hp.batch_size
            latents_rep = latents.repeat(repeat, 1, 1, 1)
            anchor_latents = _predict_noise_cfg(
                peft_unet,
                scheduler,
                current_t,
                latents_rep,
                anchor_uncond,
                anchor_cond,
                hp.train_guidance_scale,
            )
            with torch.no_grad():
                with peft_unet.disable_adapter():
                    anchor_latents_ori = _predict_noise_cfg(
                        peft_unet,
                        scheduler,
                        current_t,
                        latents_rep,
                        anchor_uncond,
                        anchor_cond,
                        hp.train_guidance_scale,
                    )

        total_loss, step_metrics = compute_spm_loss(
            target_latents=target_latents,
            positive_latents=positive_latents,
            neutral_latents=neutral_latents,
            negative_guidance=hp.negative_guidance,
            action=hp.action,
            la_strength=hp.la_strength,
            anchor_latents=anchor_latents,
            anchor_latents_ori=anchor_latents_ori,
        )
        total_loss.backward()
        if hp.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, hp.max_grad_norm, norm_type=2)
        optimizer.step()
        lr_scheduler.step()
        loss_history.append(step_metrics["total"])

    peft_unet.eval()
    lora_state_dict, lora_config = extract_peft_lora_artifacts(peft_unet)
    merged_unet, edited_keys = merge_and_unload_peft_lora(peft_unet, base_snapshot_cpu, prefix="unet.")
    backbone.unet = merged_unet
    backbone.unet.disable_gradient_checkpointing()
    edit_stats = summarize_parameter_edits(base_snapshot_cpu, backbone, edited_keys)
    wall_s = time.perf_counter() - t0

    return {
        "edited": edited_keys,
        "lora_state_dict": lora_state_dict,
        "lora_config": lora_config,
        "metrics": {
            "n_edited_tensors": len(edited_keys),
            "n_target_modules": len(target_modules),
            "n_lora_tensors": len(lora_state_dict),
            "loss_initial": loss_history[0],
            "loss_final": loss_history[-1],
            "loss_mean": sum(loss_history) / len(loss_history),
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
