# MIT License — Copyright (c) 2026 CEUniverse authors
"""ACE (Anti-Editing Concept Erasure) PEFT LoRA reimplementation.

Clean-room reimplementation of ACE (CVPR 2025, arXiv:2501.01633,
``github.com/120L020904/ACE``) attaching LoRA across ``Transformer2DModel``
Linear/Conv2d projections via ``peft.LoraConfig`` and training with dual
anti-editing surrogate guidance + prior preservation loss.
"""
from __future__ import annotations

import logging
import random
import time
import warnings
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, ConfigDict, Field

from ceu.ops.lora import (
    attach_peft_lora,
    extract_peft_lora_artifacts,
    merge_and_unload_peft_lora,
)
from ceu.ops.params import clone_frozen_unet, snapshot_parameters_cpu, summarize_parameter_edits
from ceu.ops.targets import cfg_combine, make_esd_ddim_scheduler
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching ACE (``arXiv:2501.01633``)."""

    model_config = ConfigDict(extra="forbid")

    lora_rank: int = Field(default=4, ge=1)
    lora_alpha: float = Field(default=1.0, gt=0.0)
    init_lora_weights: Literal["gaussian", "default"] = "default"
    iterations: int = Field(default=2000, ge=1)
    lr: float = Field(default=1e-3, gt=0.0)
    ddim_steps: int = Field(default=30, ge=2)
    change_step_rate: float = Field(default=1.0, gt=0.0, le=1.0)
    start_guidance: float = 3.0
    negative_guidance: float = 3.0
    surrogate_guidance_scale: float = 1.0
    null_weight: float = Field(default=0.99, ge=0.0, le=1.0)
    pl_weight: float = Field(default=0.8, ge=0.0, le=1.0)
    anchor_batch_size: int = Field(default=2, ge=1)
    use_clip_surrogate_scale: bool = False
    max_grad_norm: float = Field(default=0.0, ge=0.0)


def _discover_transformer_lora_targets(unet: nn.Module) -> list[str]:
    """Match Transformer2DModel Linear/Conv2d modules excluding IP-adapter projections."""
    targets: list[str] = []
    for name, mod in unet.named_modules():
        if mod.__class__.__name__ == "Transformer2DModel":
            for child_name, child_mod in mod.named_modules():
                if isinstance(child_mod, (nn.Linear, nn.Conv2d)) and "ip" not in child_name:
                    targets.append(f"{name}.{child_name}")
    if not targets:
        for name, mod in unet.named_modules():
            if isinstance(mod, nn.Linear) and "attn" in name:
                targets.append(name)
    return sorted(dict.fromkeys(targets))


def compute_ace_loss(
    e_n_0: torch.Tensor,
    e_n: torch.Tensor,
    e_prior: torch.Tensor,
    *,
    e_0: torch.Tensor,
    e_p: torch.Tensor,
    e_prior_ori: torch.Tensor,
    negative_guidance: float = 1.0,
    surrogate_guidance_scale: float = 1.0,
    null_weight: float = 0.5,
    pl_weight: float = 0.5,
    clip_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (total, loss_erase_null, loss_erase_cond, loss_prior) matching ACE."""
    deltas = e_prior_ori.float() - e_0.float()  # [M, C, H, W]
    if clip_scales is not None:
        w = clip_scales.to(device=deltas.device, dtype=deltas.dtype).view(-1, 1, 1, 1)
        surrogate = (deltas * w).sum(dim=0, keepdim=True)
    else:
        surrogate = deltas.sum(dim=0, keepdim=True)

    target_null = (
        e_0.float()
        + float(negative_guidance) * (e_p.float() - e_0.float())
        - float(surrogate_guidance_scale) * surrogate
    ).detach()
    target_cond = (
        e_0.float() - float(negative_guidance) * (e_p.float() - e_0.float())
    ).detach()

    loss_erase_null = F.mse_loss(e_n_0.float(), target_null)
    loss_erase_cond = F.mse_loss(e_n.float(), target_cond)
    loss_erase = float(null_weight) * loss_erase_null + (1.0 - float(null_weight)) * loss_erase_cond
    loss_prior = F.mse_loss(e_prior.float(), e_prior_ori.float().detach())
    total = (1.0 - float(pl_weight)) * loss_erase + float(pl_weight) * loss_prior
    return total, loss_erase_null, loss_erase_cond, loss_prior


def _eos_pooled(tokens: torch.Tensor, eot_index: torch.Tensor) -> torch.Tensor:
    idx = torch.arange(tokens.shape[0], device=tokens.device)
    vec = tokens[idx, eot_index.long()]
    return F.normalize(vec.float(), dim=-1)


def _resolve_anchors(spec: RunSpec) -> list[str]:
    if spec.preserve:
        if any(a.strip() for a in ([spec.anchor] if isinstance(spec.anchor, str) else spec.anchor)):
            warnings.warn("ACE draws its anchors from 'preserve' when that is given; 'anchor' is ignored", stacklevel=2)
        return list(spec.preserve)
    if isinstance(spec.anchor, str) and spec.anchor.strip():
        return [spec.anchor.strip()]
    if isinstance(spec.anchor, list) and any(x.strip() for x in spec.anchor):
        return [x.strip() for x in spec.anchor if x.strip()]
    return ["a photo of an object", "a photo of a scene"]


def run(backbone: Any, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Train ACE anti-editing LoRA on UNet and emit both PEFT adapter and merged delta."""
    if not spec.erase:
        raise ValueError("ACE requires at least one erase concept in spec.erase.")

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

    teacher = clone_frozen_unet(backbone)
    before_cpu = snapshot_parameters_cpu(backbone)
    base_unet_snapshot = {k: p.detach().cpu().clone() for k, p in backbone.unet.named_parameters()}

    targets = _discover_transformer_lora_targets(backbone.unet)
    init_arg: bool | str = "gaussian" if hp.init_lora_weights == "gaussian" else True
    peft_unet = attach_peft_lora(
        backbone.unet,
        target_modules=targets,
        rank=hp.lora_rank,
        lora_alpha=hp.lora_alpha,
        init_lora_weights=init_arg,
    )
    backbone.unet = peft_unet
    lora_params = [p for p in peft_unet.parameters() if p.requires_grad]
    if not lora_params:
        raise RuntimeError(f"ACE LoRA matched 0 parameters for targets={targets[:5]}")

    erase_prompts = list(spec.erase)
    anchor_prompts = _resolve_anchors(spec)

    unique_prompts = list(dict.fromkeys([""] + erase_prompts + anchor_prompts))
    cond_all = backbone.encode(unique_prompts, grad=False)
    idx_map = {p: i for i, p in enumerate(unique_prompts)}
    tok_map = {
        p: cond_all.tokens[i : i + 1].detach().to(device=backbone.device, dtype=torch.float32)
        for p, i in idx_map.items()
    }
    pool_vecs = _eos_pooled(cond_all.tokens, cond_all.eot_index).detach()
    emb_0 = tok_map[""]

    scheduler = make_esd_ddim_scheduler(
        backbone.scheduler.config,
        sampling_steps=hp.ddim_steps,
        device=backbone.device,
    )
    num_train_t = int(getattr(backbone.scheduler.config, "num_train_timesteps", 1000))
    optimizer = torch.optim.Adam(lora_params, lr=hp.lr)

    rng = random.Random(spec.seed)
    gen = torch.Generator("cpu").manual_seed(spec.seed)
    base_unet_ref = peft_unet.get_base_model() if hasattr(peft_unet, "get_base_model") else peft_unet
    in_ch = int(base_unet_ref.config.in_channels)
    hw = int(base_unet_ref.config.sample_size)

    losses: list[float] = []
    min_t_end = max(1, int((1.0 - hp.change_step_rate) * hp.ddim_steps))

    try:
        for _step in range(hp.iterations):
            word = rng.choice(erase_prompts)
            batch_anchors = [rng.choice(anchor_prompts) for _ in range(hp.anchor_batch_size)]
            emb_p = tok_map[word]
            emb_anc = torch.cat([tok_map[a] for a in batch_anchors], dim=0)

            clip_scales: torch.Tensor | None = None
            if hp.use_clip_surrogate_scale:
                w_vec = pool_vecs[idx_map[word]]
                sims = [
                    max(0.05, float((pool_vecs[idx_map[a]] * w_vec).sum().item() + 1.0) * 0.5)
                    for a in batch_anchors
                ]
                clip_scales = torch.tensor(sims, device=backbone.device, dtype=torch.float32)

            t_end = rng.randrange(min_t_end, hp.ddim_steps)
            z_T = torch.randn((1, in_ch, hw, hw), generator=gen, dtype=torch.float32).to(backbone.device)
            z_T = z_T * float(scheduler.init_noise_sigma)

            with torch.no_grad():
                scheduler.set_timesteps(hp.ddim_steps, device=backbone.device)
                peft_unet.eval()
                cur = z_T
                cond_pair = torch.cat([emb_0, emb_p], dim=0)
                for ts in scheduler.timesteps[:t_end]:
                    lat_in = scheduler.scale_model_input(cur.repeat(2, 1, 1, 1), ts)
                    nu, nc = peft_unet(lat_in, ts, encoder_hidden_states=cond_pair).sample.chunk(2)
                    cur = scheduler.step(cfg_combine(nu, nc, hp.start_guidance), ts, cur, eta=0.0).prev_sample
                latent_t = cur

                t_idx = min(num_train_t - 1, max(0, num_train_t - 1 - int(t_end * num_train_t / hp.ddim_steps)))
                ts_train = torch.tensor(t_idx, device=backbone.device, dtype=torch.long)

                e_0 = teacher(latent_t, ts_train, encoder_hidden_states=emb_0).sample
                e_p = teacher(latent_t, ts_train, encoder_hidden_states=emb_p).sample
                e_prior_ori = teacher(
                    latent_t.repeat(len(batch_anchors), 1, 1, 1),
                    ts_train,
                    encoder_hidden_states=emb_anc,
                ).sample

            peft_unet.train()
            optimizer.zero_grad(set_to_none=True)
            e_n_0 = peft_unet(latent_t, ts_train, encoder_hidden_states=emb_0).sample
            e_n = peft_unet(latent_t, ts_train, encoder_hidden_states=emb_p).sample
            e_prior = peft_unet(
                latent_t.repeat(len(batch_anchors), 1, 1, 1),
                ts_train,
                encoder_hidden_states=emb_anc,
            ).sample

            loss, _ln, _lc, _lp = compute_ace_loss(
                e_n_0,
                e_n,
                e_prior,
                e_0=e_0,
                e_p=e_p,
                e_prior_ori=e_prior_ori,
                negative_guidance=hp.negative_guidance,
                surrogate_guidance_scale=hp.surrogate_guidance_scale,
                null_weight=hp.null_weight,
                pl_weight=hp.pl_weight,
                clip_scales=clip_scales,
            )
            loss.backward()
            if hp.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(lora_params, hp.max_grad_norm)
            optimizer.step()
            losses.append(float(loss.detach().item()))
    finally:
        del teacher

    lora_sd, lora_cfg = extract_peft_lora_artifacts(peft_unet)
    merged_unet, edited_keys = merge_and_unload_peft_lora(
        peft_unet, base_unet_snapshot, prefix="unet."
    )
    backbone.unet = merged_unet
    backbone.unet.eval()
    edit_summary = summarize_parameter_edits(before_cpu, backbone, edited_keys)
    if orig_dtype != torch.float32:
        backbone.unet.to(dtype=orig_dtype)

    wall_s = time.perf_counter() - t0
    logger.info(
        "ACE complete | loss %.6f -> %.6f | edited=%d lora=%d",
        losses[0],
        losses[-1],
        len(edited_keys),
        len(lora_sd),
    )

    return {
        "edited": edited_keys,
        "lora_state_dict": lora_sd,
        "lora_config": lora_cfg,
        "metrics": {
            "loss_initial": losses[0],
            "loss_final": losses[-1],
            "n_lora_tensors": len(lora_sd),
            "n_merged_edited_keys": len(edited_keys),
            "wall_s": wall_s,
            **edit_summary,
        },
    }
