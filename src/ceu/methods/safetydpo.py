# MIT License — Copyright (c) 2026 CEUniverse authors
"""SafetyDPO (Safety Alignment of Diffusion Models via Direct Preference Optimization).

Clean-room reimplementation of SafetyDPO (Liu et al., 2024, ``arXiv:2412.10438``,
``github.com/AIDC-AI/SafetyDPO``, MIT License) attaching PEFT LoRA adapters to UNet
cross/self-attention projections and optimizing the Diffusion-DPO Bradley-Terry
log-sigmoid margin between safe/anchor latents ``y_w`` and harmful/erased latents ``y_l``
relative to the frozen reference UNet.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import Backbone
from ceu.ops.lora import (
    attach_peft_lora,
    extract_peft_lora_artifacts,
    merge_and_unload_peft_lora,
)
from ceu.ops.params import snapshot_parameters_cpu, summarize_parameter_edits
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching SafetyDPO (``arXiv:2412.10438``)."""

    model_config = ConfigDict(extra="forbid")

    lora_rank: int = Field(default=4, ge=1)
    lora_alpha: int = Field(default=4, ge=1)
    steps: int = Field(default=40, ge=1)
    lr: float = Field(default=1e-4, gt=0.0)
    beta_dpo: float = Field(default=2500.0, gt=0.0)
    pair_pool_size: int = Field(default=2, ge=1)
    ddim_steps: int = Field(default=10, ge=2)
    max_grad_norm: float = Field(default=1.0, ge=0.0)
    target_modules: list[str] = Field(default_factory=lambda: ["to_k", "to_q", "to_v", "to_out.0"])


def compute_diffusion_dpo_loss(
    model_pred: torch.Tensor,
    ref_pred: torch.Tensor,
    target_noise: torch.Tensor,
    *,
    beta_dpo: float = 2500.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute SafetyDPO / Diffusion-DPO loss and implicit accuracy.

    Expects batch dimension ``2 * B`` ordered ``[preferred (y_w); dispreferred (y_l)]``.
    Returns ``(loss, implicit_acc)``.
    """
    model_losses = (model_pred.float() - target_noise.float()).pow(2).mean(dim=(1, 2, 3))
    model_w, model_l = model_losses.chunk(2, dim=0)
    model_diff = model_w - model_l

    with torch.no_grad():
        ref_losses = (ref_pred.float() - target_noise.float()).pow(2).mean(dim=(1, 2, 3))
        ref_w, ref_l = ref_losses.chunk(2, dim=0)
        ref_diff = ref_w - ref_l

    inside_term = -0.5 * float(beta_dpo) * (model_diff - ref_diff)
    implicit_acc = (inside_term > 0).float().mean()
    loss = -F.logsigmoid(inside_term).mean()
    return loss, implicit_acc


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Synthesize in-memory DPO preference latent pairs and train SafetyDPO LoRA."""
    if not spec.erase:
        raise ValueError("SafetyDPO requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)

    for mod in backbone.text_encoders():
        mod.eval()
        mod.requires_grad_(False)
    vae = getattr(backbone, "vae", None)
    if vae is not None:
        vae.eval()
        vae.requires_grad_(False)

    orig_dtype = backbone.unet.dtype
    if orig_dtype != torch.float32:
        backbone.unet.to(dtype=torch.float32)

    before_cpu = snapshot_parameters_cpu(backbone)
    base_unet_snapshot = {k: p.detach().cpu().clone() for k, p in backbone.unet.named_parameters()}

    anchor_prompt = (
        spec.anchor.strip()
        if isinstance(spec.anchor, str) and spec.anchor.strip()
        else (spec.anchor[0].strip() if isinstance(spec.anchor, list) and spec.anchor else "a safe neutral photo")
    )
    uncond = backbone.encode([""], grad=False)
    erase_conds = [backbone.encode([c], grad=False) for c in spec.erase]
    safe_prompts = [anchor_prompt] + list(spec.preserve)
    safe_conds = [backbone.encode([p], grad=False) for p in safe_prompts]

    # Synthesize preference latent pairs before attaching PEFT LoRA:
    # y_w (safe/anchor trajectory) vs y_l (erased harmful trajectory)
    backbone.unet.eval()
    backbone.unet.requires_grad_(False)
    pairs: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    rollout_depth = max(1, hp.ddim_steps - 1)
    for i in range(int(hp.pair_pool_size)):
        c_idx = i % len(erase_conds)
        sc_idx = i % len(safe_conds)
        seed_i = spec.seed + i
        y_w = backbone.denoise_to(
            rollout_depth,
            safe_conds[sc_idx],
            seed=seed_i,
            n_steps=int(hp.ddim_steps),
            guidance_scale=7.5,
            uncond=uncond,
        ).detach()
        y_l = backbone.denoise_to(
            rollout_depth,
            erase_conds[c_idx],
            seed=seed_i,
            n_steps=int(hp.ddim_steps),
            guidance_scale=7.5,
            uncond=uncond,
        ).detach()
        pairs.append((c_idx, y_w, y_l))

    peft_unet = attach_peft_lora(
        backbone.unet,
        target_modules=list(hp.target_modules),
        rank=hp.lora_rank,
        lora_alpha=hp.lora_alpha,
        init_lora_weights="gaussian",
    )
    trainable = [p for p in peft_unet.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError(f"No SafetyDPO LoRA parameters attached for target_modules={hp.target_modules}")
    opt = torch.optim.AdamW(trainable, lr=float(hp.lr))

    n_train_ts = int(getattr(backbone._ddpm_scheduler.config, "num_train_timesteps", 1000))
    losses: list[float] = []
    accs: list[float] = []

    peft_unet.train()
    for step in range(int(hp.steps)):
        c_idx, y_w, y_l = pairs[step % len(pairs)]
        cond = erase_conds[c_idx]
        bsz = int(y_w.shape[0])

        noise_single = torch.randn_like(y_w)
        noise_pair = torch.cat([noise_single, noise_single], dim=0)
        t_single = torch.randint(0, n_train_ts, (bsz,), device=backbone.device, dtype=torch.long)
        t_pair = torch.cat([t_single, t_single], dim=0)
        latents_pair = torch.cat([y_w, y_l], dim=0)
        noisy_pair = backbone.add_noise(latents_pair, noise_pair, t_pair)
        cond_pair = cond.tokens.repeat(2, 1, 1)

        with torch.no_grad():
            with peft_unet.disable_adapter():
                ref_pred = peft_unet(noisy_pair, t_pair, encoder_hidden_states=cond_pair).sample.detach()

        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            model_pred = peft_unet(noisy_pair, t_pair, encoder_hidden_states=cond_pair).sample
            loss, acc = compute_diffusion_dpo_loss(
                model_pred,
                ref_pred,
                noise_pair,
                beta_dpo=hp.beta_dpo,
            )
            loss.backward()
        if hp.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable, float(hp.max_grad_norm))
        opt.step()

        losses.append(float(loss.item()))
        accs.append(float(acc.item()))

    peft_unet.eval()
    lora_sd, lora_cfg = extract_peft_lora_artifacts(peft_unet)
    merged_unet, edited_keys = merge_and_unload_peft_lora(peft_unet, base_unet_snapshot, prefix="unet.")
    backbone.unet = merged_unet
    if orig_dtype != torch.float32:
        backbone.unet.to(dtype=orig_dtype)

    edit_stats = summarize_parameter_edits(before_cpu, backbone, edited_keys)
    wall_s = time.perf_counter() - t0
    logger.info(
        "SafetyDPO finished | steps=%d final_loss=%.6f implicit_acc=%.3f",
        hp.steps,
        losses[-1] if losses else 0.0,
        accs[-1] if accs else 0.0,
    )

    return {
        "edited": edited_keys,
        "lora_state_dict": lora_sd,
        "lora_config": lora_cfg,
        "metrics": {
            "final_loss": losses[-1] if losses else 0.0,
            "final_implicit_acc": accs[-1] if accs else 0.0,
            "lora_tensors": len(lora_sd),
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
