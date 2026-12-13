# MIT License — Copyright (c) 2026 CEUniverse authors
# Clean-room implementation of Safe Self-Distillation (Kim et al., NeurIPS 2023 Workshop /
# arXiv:2305.10120; fixes the zero-gradient double-detach bug present in erase-eval train_sdd.py).
"""Safe Self-Distillation (SDD) concept erasure via EMA trajectory rollout."""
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
    clone_frozen_unet,
    configure_trainable_params,
    snapshot_parameters_cpu,
    summarize_parameter_edits,
)
from ceu.ops.targets import (
    make_esd_ddim_scheduler,
    partial_ddim_rollout,
    resolve_esd_timestep,
)
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": False, "anchor": True}


class HParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    selector: TrainParamSelector = "xattn"
    steps: int = Field(default=1500, ge=1)
    lr: float = Field(default=1e-5, gt=0.0)
    weight_decay: float = Field(default=1e-2, ge=0.0)
    max_grad_norm: float = Field(default=1.0, ge=0.0)
    ema_decay: float = Field(default=0.998, ge=0.0, lt=1.0)
    ddim_steps: int = Field(default=50, ge=1)
    guidance_scale: float = 7.5
    min_step_index: int = Field(default=0, ge=0)
    max_step_index: int | None = Field(default=None, ge=0)
    timestep_mode: Literal["ddim_exact", "ddpm_bin"] = "ddpm_bin"
    multi_concept_mode: Literal["iterative", "random", "composite", "sequential"] = "random"
    batch_size: int = Field(default=1, ge=1)


def _resolve_anchor_prompts(spec: RunSpec) -> list[str]:
    if isinstance(spec.anchor, str):
        return [spec.anchor] * len(spec.erase)
    if len(spec.anchor) == 0:
        return [""] * len(spec.erase)
    if len(spec.anchor) == 1:
        return [spec.anchor[0]] * len(spec.erase)
    if len(spec.anchor) == len(spec.erase):
        return list(spec.anchor)
    raise ValueError(
        f"anchor list length ({len(spec.anchor)}) must be 0, 1, or match erase length ({len(spec.erase)})"
    )


def _select_concept_pair(
    erase_list: list[str],
    anchor_list: list[str],
    *,
    step_idx: int,
    total_steps: int,
    mode: Literal["iterative", "random", "composite", "sequential"],
    rng: random.Random,
) -> tuple[str, str]:
    if mode == "composite":
        erase_text = ", ".join(erase_list)
        non_empty = [a for a in anchor_list if a.strip()]
        anchor_text = ", ".join(dict.fromkeys(non_empty)) if non_empty else ""
        return erase_text, anchor_text
    if mode == "iterative":
        idx = step_idx % len(erase_list)
        return erase_list[idx], anchor_list[idx]
    if mode == "sequential":
        block = max(1, (total_steps + len(erase_list) - 1) // len(erase_list))
        idx = min(len(erase_list) - 1, step_idx // block)
        return erase_list[idx], anchor_list[idx]
    if mode == "random":
        idx = rng.randrange(len(erase_list))
        return erase_list[idx], anchor_list[idx]
    raise ValueError(f"unknown multi_concept_mode: {mode!r}")


def sdd_train_step(
    student: nn.Module,
    ema_teacher: nn.Module,
    scheduler: DDIMScheduler,
    *,
    uncond_tokens: torch.Tensor,
    erase_tokens: torch.Tensor,
    anchor_tokens: torch.Tensor,
    latents_z_T: torch.Tensor,
    stop_index: int,
    guidance_scale: float = 7.5,
    timestep_mode: Literal["ddim_exact", "ddpm_bin"] = "ddpm_bin",
    num_train_timesteps: int = 1000,
    rng: random.Random | None = None,
    precomputed_timestep: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Compute a single SDD MSE loss between student(z_t, c_erase) and stopgrad student(z_t, c_anchor)."""
    bs = latents_z_T.shape[0]
    timestep = (
        precomputed_timestep.to(device=latents_z_T.device, dtype=torch.long)
        if precomputed_timestep is not None
        else resolve_esd_timestep(
            scheduler,
            stop_index,
            mode=timestep_mode,
            num_train_timesteps=num_train_timesteps,
            rng=rng,
            device=latents_z_T.device,
        )
    )
    t_batch = timestep.repeat(bs) if timestep.ndim == 0 else timestep

    with torch.no_grad():
        latents = partial_ddim_rollout(
            ema_teacher,
            scheduler,
            latents_z_T,
            uncond_tokens,
            erase_tokens,
            stop_index,
            guidance_scale=guidance_scale,
        )
        student_in = scheduler.scale_model_input(latents, t_batch[0])
        pred_anchor = student(student_in, t_batch, encoder_hidden_states=anchor_tokens).sample

    student_in_grad = scheduler.scale_model_input(latents, t_batch[0])
    pred_erase = student(student_in_grad, t_batch, encoder_hidden_states=erase_tokens).sample
    loss = F.mse_loss(pred_erase.float(), pred_anchor.detach().float())
    return loss, int(t_batch[0].item())


def run(
    backbone: Any,
    spec: RunSpec,
    hp: HParams,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Run SDD training and copy EMA teacher weights back into backbone.unet."""
    anchor_prompts = _resolve_anchor_prompts(spec)
    selected_names, trainable_params = configure_trainable_params(backbone, hp.selector)
    before_cpu = snapshot_parameters_cpu(backbone)
    ema_teacher = clone_frozen_unet(backbone)

    ddim = make_esd_ddim_scheduler(backbone.scheduler.config, hp.ddim_steps, backbone.device)
    hi_step = (
        min(hp.max_step_index, hp.ddim_steps - 1)
        if hp.max_step_index is not None
        else (hp.ddim_steps - 1)
    )
    if hp.min_step_index > hi_step:
        raise ValueError(f"min_step_index ({hp.min_step_index}) > max_step_index ({hi_step})")

    cond_cache: dict[str, torch.Tensor] = {}

    def _get_cond(prompt_text: str) -> torch.Tensor:
        cached = cond_cache.get(prompt_text)
        if cached is None:
            cached = backbone.encode([prompt_text] * hp.batch_size, grad=False).tokens.detach()
            cond_cache[prompt_text] = cached
        return cached

    optimizer = torch.optim.AdamW(trainable_params, lr=hp.lr, weight_decay=hp.weight_decay)
    rng = random.Random(spec.seed)
    gen = torch.Generator(device="cpu").manual_seed(spec.seed)
    num_train_timesteps = int(getattr(backbone.scheduler.config, "num_train_timesteps", 1000))

    in_channels = int(backbone.unet.config.in_channels)
    spatial = int(backbone.unet.config.sample_size)
    latent_shape = (hp.batch_size, in_channels, spatial, spatial)

    param_map = dict(backbone.unet.named_parameters())
    ema_map = dict(ema_teacher.named_parameters())
    selected_unet_names = [n.removeprefix("unet.") for n in selected_names]

    losses: list[float] = []
    for step_idx in range(hp.steps):
        erase_text, anchor_text = _select_concept_pair(
            list(spec.erase),
            anchor_prompts,
            step_idx=step_idx,
            total_steps=hp.steps,
            mode=hp.multi_concept_mode,
            rng=rng,
        )
        stop_index = rng.randint(hp.min_step_index, hi_step)
        z_T = torch.randn(latent_shape, generator=gen, dtype=backbone.dtype).to(backbone.device)
        z_T = z_T * float(ddim.init_noise_sigma)

        loss, t_val = sdd_train_step(
            backbone.unet,
            ema_teacher,
            ddim,
            uncond_tokens=_get_cond(""),
            erase_tokens=_get_cond(erase_text),
            anchor_tokens=_get_cond(anchor_text),
            latents_z_T=z_T,
            stop_index=stop_index,
            guidance_scale=hp.guidance_scale,
            timestep_mode=hp.timestep_mode,
            num_train_timesteps=num_train_timesteps,
            rng=rng,
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if hp.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, hp.max_grad_norm)
        optimizer.step()

        with torch.no_grad():
            for rel_name in selected_unet_names:
                p_stu = param_map[rel_name]
                p_ema = ema_map[rel_name]
                p_ema.data.mul_(hp.ema_decay).add_(p_stu.detach().data, alpha=1.0 - hp.ema_decay)

        loss_f = float(loss.detach().item())
        losses.append(loss_f)
        if step_idx == 0 or (step_idx + 1) % max(1, hp.steps // 10) == 0 or step_idx + 1 == hp.steps:
            logger.info("step=%d/%d t=%d loss=%.6f", step_idx + 1, hp.steps, t_val, loss_f)

    # SDD deploys the EMA teacher parameters into backbone.unet
    with torch.no_grad():
        for rel_name in selected_unet_names:
            param_map[rel_name].data.copy_(ema_map[rel_name].data)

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
