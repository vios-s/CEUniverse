# NON-COMMERCIAL RESEARCH USE ONLY; not covered by the repository's MIT License.
# NOTICE: runs TRCE Stage 1 by default, so it is isolated with it. See LICENSE-NONCOMMERCIAL.md in this folder.
# Clean-room reimplementation of TRCE Stage 2 Trajectory Contrastive Fine-Tuning
# (Chen et al., ICCV 2025, arXiv:2503.07389; upstream https://github.com/ddgoodgood/TRCE, no licence stated).
"""TRCE Stage 2: contrastive early-trajectory hinge fine-tuning on attn1 + attn2.to_q."""
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, ConfigDict, Field

from ceu.methods_nc import trce_stage1
from ceu.ops.params import (
    TrainParamSelector,
    clone_frozen_unet,
    configure_trainable_params,
    load_released_weights,
    snapshot_parameters_cpu,
    summarize_parameter_edits,
)
from ceu.ops.targets import (
    make_esd_ddim_scheduler,
    partial_ddim_rollout,
)
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": True, "anchor": True}


class HParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_stage1_first: bool = True
    stage1_delta_dir: str | None = None
    stage1_hparams: dict[str, Any] = Field(default_factory=dict)
    selector: TrainParamSelector = "trce_stage2"
    steps: int = Field(default=300, ge=1)
    batch_size: int = Field(default=1, ge=1)
    lr: float = Field(default=1e-6, gt=0.0)
    weight_decay: float = Field(default=1e-2, ge=0.0)
    # The official code never clears gradients, so each step follows their running sum; lr was tuned that way.
    accumulate_grads: bool = True
    max_grad_norm: float = Field(default=0.0, ge=0.0)
    ddim_steps: int = Field(default=50, ge=2)
    max_early_timestep: int = Field(default=25, ge=0)
    trajectory_guidance_scale: float = 3.0
    ref_guidance_scale: float = 15.0
    beta: float = Field(default=1.0, gt=0.0)
    margin: float = 0.01
    preserve_scale: float = Field(default=100.0, ge=0.0)
    # The authors' released UNet (stages 1 and 2). If set, it is loaded as is: nothing is trained and erase, anchor and preserve have
    # no effect.
    pretrained_path: str | None = None


def _resolve_anchors(spec: RunSpec) -> list[str]:
    if isinstance(spec.anchor, str):
        return [spec.anchor.strip() if spec.anchor.strip() else "a photo"] * len(spec.erase)
    if len(spec.anchor) == 0:
        return ["a photo"] * len(spec.erase)
    if len(spec.anchor) == 1:
        val = spec.anchor[0].strip() if spec.anchor[0].strip() else "a photo"
        return [val] * len(spec.erase)
    if len(spec.anchor) == len(spec.erase):
        return [a.strip() if a.strip() else "a photo" for a in spec.anchor]
    raise ValueError(
        f"anchor list length ({len(spec.anchor)}) must be 0, 1, or match erase length ({len(spec.erase)})"
    )


def trce_stage2_step(
    unet_ft: nn.Module,
    unet_ref: nn.Module,
    unet_reg: nn.Module,
    *,
    z_erase: torch.Tensor,
    t_erase: torch.Tensor,
    z_pres: torch.Tensor,
    t_pres: torch.Tensor,
    uncond_tokens: torch.Tensor,
    neg_tokens: torch.Tensor,
    safe_tokens: torch.Tensor,
    pres_cond_tokens: torch.Tensor,
    ref_guidance_scale: float = 15.0,
    beta: float = 1.0,
    margin: float = 0.01,
    preserve_scale: float = 100.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute TRCE Stage 2 contrastive trajectory hinge loss + Stage-1 regularization loss."""
    with torch.no_grad():
        uncond_ref = unet_ref(z_erase, t_erase, encoder_hidden_states=uncond_tokens).sample
        safe_ref = unet_ref(z_erase, t_erase, encoder_hidden_states=safe_tokens).sample
        neg_ref = unet_ref(z_erase, t_erase, encoder_hidden_states=neg_tokens).sample
        prefer_ref = safe_ref + float(ref_guidance_scale) * (safe_ref - uncond_ref)
        reject_ref = neg_ref + float(ref_guidance_scale) * (neg_ref - uncond_ref)
        reg_pres = unet_reg(z_pres, t_pres, encoder_hidden_states=pres_cond_tokens).sample

    ft_neg = unet_ft(z_erase, t_erase, encoder_hidden_states=neg_tokens).sample
    pref_neg = F.mse_loss(ft_neg.float(), prefer_ref.float(), reduction="none").mean(dim=(1, 2, 3))
    rej_neg = F.mse_loss(ft_neg.float(), reject_ref.float(), reduction="none").mean(dim=(1, 2, 3))
    loss_neg = torch.clamp(float(beta) * (pref_neg - rej_neg + float(margin)), min=0.0)

    ft_unc = unet_ft(z_erase, t_erase, encoder_hidden_states=uncond_tokens).sample
    pref_unc = F.mse_loss(ft_unc.float(), prefer_ref.float(), reduction="none").mean(dim=(1, 2, 3))
    rej_unc = F.mse_loss(ft_unc.float(), reject_ref.float(), reduction="none").mean(dim=(1, 2, 3))
    loss_unc = torch.clamp(float(beta) * (pref_unc - rej_unc + float(margin)), min=0.0)

    loss_target = (0.5 * (loss_neg + loss_unc)).mean()
    ft_pres = unet_ft(z_pres, t_pres, encoder_hidden_states=pres_cond_tokens).sample
    loss_preserve = F.mse_loss(ft_pres.float(), reg_pres.float())

    total_loss = loss_target + float(preserve_scale) * loss_preserve
    return total_loss, loss_target.detach(), loss_preserve.detach()


def run(
    backbone: Any,
    spec: RunSpec,
    hp: HParams,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Run TRCE Stage 2 (optionally after Stage 1 closed-form K/V editing) on backbone.unet."""
    if hp.pretrained_path is not None:
        return load_released_weights(backbone, backbone.unet, hp.pretrained_path, "unet")
    unet_ref = clone_frozen_unet(backbone)

    stage1_keys: list[str] = []
    if hp.stage1_delta_dir is not None:
        import json

        delta_path = Path(hp.stage1_delta_dir)
        meta = json.loads((delta_path / "delta.json").read_text())
        stage1_keys = list(meta.get("keys", []))
        backbone.load_delta(delta_path)
        logger.info("Loaded Stage 1 delta (%d keys) from %s", len(stage1_keys), delta_path)
    elif hp.run_stage1_first:
        s1_hp = trce_stage1.HParams(**hp.stage1_hparams)
        s1_out = trce_stage1.run(backbone, spec, s1_hp, logger)
        stage1_keys = list(s1_out.get("edited", []))
        logger.info("Completed TRCE Stage 1 edit (%d keys)", len(stage1_keys))

    unet_reg = clone_frozen_unet(backbone)
    stage2_keys, trainable_params = configure_trainable_params(backbone, hp.selector)
    after_s1_cpu = snapshot_parameters_cpu(backbone)

    ddim: DDIMScheduler = make_esd_ddim_scheduler(
        backbone.scheduler.config, hp.ddim_steps, backbone.device
    )
    anchor_list = _resolve_anchors(spec)
    preserve_prompts = list(spec.preserve) if spec.preserve else [""]

    unique_prompts = sorted(set(spec.erase) | set(anchor_list) | set(preserve_prompts) | {""})
    cond_cache = {
        p: backbone.encode([p] * hp.batch_size, grad=False).tokens.detach()
        for p in unique_prompts
    }

    optimizer = torch.optim.AdamW(
        trainable_params, lr=hp.lr, betas=(0.9, 0.999), weight_decay=hp.weight_decay, eps=1e-8
    )
    rng = random.Random(spec.seed)
    gen = torch.Generator("cpu").manual_seed(spec.seed)

    in_c = int(backbone.unet.config.in_channels)
    sp = int(backbone.unet.config.sample_size)
    latent_shape = (hp.batch_size, in_c, sp, sp)
    max_early = min(hp.max_early_timestep, hp.ddim_steps - 1)
    max_full = hp.ddim_steps - 1

    losses: list[float] = []
    target_losses: list[float] = []
    preserve_losses: list[float] = []

    for step_idx in range(hp.steps):
        c_idx = step_idx % len(spec.erase)
        neg_p = spec.erase[c_idx]
        safe_p = anchor_list[c_idx]
        pres_p = preserve_prompts[step_idx % len(preserve_prompts)]

        stop_erase = rng.randint(0, max_early)
        stop_pres = rng.randint(0, max_full)
        z_T_e = (
            torch.randn(latent_shape, generator=gen, dtype=backbone.dtype).to(backbone.device)
            * float(ddim.init_noise_sigma)
        )
        z_T_p = (
            torch.randn(latent_shape, generator=gen, dtype=backbone.dtype).to(backbone.device)
            * float(ddim.init_noise_sigma)
        )

        with torch.no_grad():
            z_erase = partial_ddim_rollout(
                unet_ref,  # erasure trajectories come from the original model
                ddim,
                z_T_e,
                cond_cache[""],
                cond_cache[neg_p],
                stop_erase,
                guidance_scale=hp.trajectory_guidance_scale,
            )
            t_erase = ddim.timesteps[stop_erase].to(device=backbone.device, dtype=torch.long)
            z_erase_in = ddim.scale_model_input(z_erase, t_erase)

            z_pres = partial_ddim_rollout(
                unet_reg,
                ddim,
                z_T_p,
                cond_cache[""],
                cond_cache[pres_p],
                stop_pres,
                guidance_scale=hp.trajectory_guidance_scale,
            )
            t_pres = ddim.timesteps[stop_pres].to(device=backbone.device, dtype=torch.long)
            z_pres_in = ddim.scale_model_input(z_pres, t_pres)

        loss, l_tgt, l_pres = trce_stage2_step(
            backbone.unet,
            unet_ref,
            unet_reg,
            z_erase=z_erase_in,
            t_erase=t_erase.repeat(hp.batch_size),
            z_pres=z_pres_in,
            t_pres=t_pres.repeat(hp.batch_size),
            uncond_tokens=cond_cache[""],
            neg_tokens=cond_cache[neg_p],
            safe_tokens=cond_cache[safe_p],
            pres_cond_tokens=cond_cache[pres_p],
            ref_guidance_scale=hp.ref_guidance_scale,
            beta=hp.beta,
            margin=hp.margin,
            preserve_scale=hp.preserve_scale,
        )

        if not hp.accumulate_grads:
            optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if hp.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, hp.max_grad_norm)
        optimizer.step()

        loss_f = float(loss.detach().item())
        losses.append(loss_f)
        target_losses.append(float(l_tgt.item()))
        preserve_losses.append(float(l_pres.item()))
        if step_idx == 0 or (step_idx + 1) % max(1, hp.steps // 10) == 0 or step_idx + 1 == hp.steps:
            logger.info(
                "step=%d/%d loss=%.6f target=%.6f preserve=%.6f",
                step_idx + 1,
                hp.steps,
                loss_f,
                target_losses[-1],
                preserve_losses[-1],
            )

    edit_stats = summarize_parameter_edits(after_s1_cpu, backbone, stage2_keys)
    backbone.unet.eval()
    combined_edited = sorted(set(stage1_keys) | set(stage2_keys))
    return {
        "edited": combined_edited,
        "metrics": {
            "loss_initial": losses[0],
            "loss_final": losses[-1],
            "target_loss_final": target_losses[-1],
            "preserve_loss_final": preserve_losses[-1],
            "n_stage1_keys": len(stage1_keys),
            "n_stage2_keys": len(stage2_keys),
            **edit_stats,
        },
    }
