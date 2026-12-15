# MIT License — Copyright (c) 2026 CEUniverse authors
"""Mosaic (Compositional Multi-Concept Erasure via Vector Field Blending).

Clean-room reimplementation of Mosaic (``arXiv:2605.25574``,
``github.com/hyeonho-jo/Mosaic``) attaching PEFT LoRA adapters on FLUX MMDiT
cross-conditioning projections (``add_k_proj``, ``add_q_proj``) and alternating
bi-level steps:
  - Upper step: negative-guidance rectified flow ESD loss + dual-stream attention deactivation.
  - Lower step: preserve flow-matching loss + Multi-Instance InfoNCE steering loss.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import FlowMatchEulerDiscreteScheduler
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import TextCond
from ceu.backbones.flux_mmdit import set_flux_scheduler_timesteps
from ceu.ops.attention import capture_flux_cross_attention
from ceu.ops.lora import (
    attach_peft_lora,
    extract_peft_lora_artifacts,
    merge_and_unload_peft_lora,
)
from ceu.ops.params import snapshot_parameters_cpu, summarize_parameter_edits
from ceu.ops.targets import negative_guidance_target
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching Mosaic target-erasure LoRA training (``arXiv:2605.25574``)."""

    model_config = ConfigDict(extra="forbid")

    lora_rank: int = Field(default=4, ge=1)
    lora_alpha: int = Field(default=4, ge=1)
    steps: int = Field(default=12, ge=1)
    lr: float = Field(default=1e-4, gt=0.0)
    negative_guidance: float = Field(default=1.0, ge=0.0)
    guidance_scale: float = 3.5
    lamb_esd: float = Field(default=1.0, ge=0.0)
    lamb_attn: float = Field(default=0.5, ge=0.0)
    lamb_prior: float = Field(default=0.5, ge=0.0)
    lamb_infonce: float = Field(default=0.2, ge=0.0)
    temperature: float = Field(default=0.07, gt=0.0)
    sampling_steps: int = Field(default=28, ge=1)
    max_grad_norm: float = Field(default=1.0, ge=0.0)
    target_modules: list[str] = Field(default_factory=lambda: ["add_k_proj", "add_q_proj"])
    gradient_checkpointing: bool | None = None


def calculate_steer_loss(
    unlearn_attn: torch.Tensor,
    neg_attn: torch.Tensor,
    irr_attn_list: list[torch.Tensor],
    *,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Compute Multi-Instance InfoNCE steering loss (``target_erasure/utils/infoNCE.py``).

    Args:
        unlearn_attn: ``[B, N_u, D]`` token attention spatial profiles (student).
        neg_attn: ``[B, N_n, D]`` synonym/target concept attention profiles.
        irr_attn_list: List of ``[B, N_k, D]`` irrelevant preserve concept profiles.
    """
    u = unlearn_attn.float().mean(dim=1, keepdim=True)
    n = neg_attn.float().mean(dim=1, keepdim=True)
    irr = torch.cat([item.float().mean(dim=1, keepdim=True) for item in irr_attn_list], dim=1)

    pn_embeds = torch.cat([u, irr], dim=1)
    pn_norm = F.normalize(pn_embeds, p=2, dim=2)
    neg_norm = F.normalize(n, p=2, dim=2)

    logits = torch.einsum("bnc,bmc->bnm", neg_norm, pn_norm) / float(temperature)
    nominator = torch.logsumexp(logits[:, :, : n.shape[1]], dim=(1, 2))
    denominator = torch.logsumexp(logits, dim=(1, 2))
    return torch.mean(nominator - denominator)


def compute_flux_attn_deactivation(
    attn_maps: dict[str, torch.Tensor],
    token_mask: torch.Tensor,
) -> torch.Tensor:
    """Summed L2 norm of image-to-text dual-stream attention probs on active tokens."""
    if not attn_maps:
        return torch.tensor(0.0, device=token_mask.device, dtype=torch.float32)
    mask_f = token_mask.to(dtype=torch.float32)
    total = torch.tensor(0.0, device=token_mask.device, dtype=torch.float32)
    for probs in attn_maps.values():
        m = mask_f.to(device=probs.device, dtype=probs.dtype).view(probs.shape[0], 1, 1, probs.shape[3])
        total = total + torch.norm(probs * m, dim=(0, 1)).mean()
    return total / float(len(attn_maps))


def _attn_profile_from_maps(
    attn_maps: dict[str, torch.Tensor],
    token_mask: torch.Tensor,
) -> torch.Tensor:
    """Extract spatial attention profiles ``[B, n_active_tok, L_img]`` from dual-stream maps."""
    first = next(iter(attn_maps.values()))
    n_tok = min(max(1, int(token_mask[0].sum().item())), int(first.shape[3]))
    acc = torch.zeros(
        (first.shape[0], first.shape[2], n_tok),
        device=first.device,
        dtype=first.dtype,
    )
    for probs in attn_maps.values():
        acc = acc + probs[:, :, :, :n_tok].mean(dim=1)
    head_avg = acc / float(len(attn_maps))  # [B, L_img, n_tok]
    return head_avg.permute(0, 2, 1)  # [B, n_tok, L_img]


def _predict_flux(
    model: nn.Module,
    x_t: torch.Tensor,
    t: torch.Tensor,
    cond: TextCond,
    guidance_scale: float,
    num_train_timesteps: int,
) -> torch.Tensor:
    bs = x_t.shape[0]
    t_vec = t if torch.is_tensor(t) else torch.tensor(t, device=x_t.device, dtype=x_t.dtype)
    t_norm = t_vec.to(device=x_t.device, dtype=x_t.dtype).reshape(-1).expand(bs) / float(num_train_timesteps)
    use_guid = bool(getattr(getattr(model, "config", None), "guidance_embeds", False))
    guid_arg = (
        torch.full((bs,), float(guidance_scale), device=x_t.device, dtype=x_t.dtype)
        if use_guid
        else None
    )
    return model(
        hidden_states=x_t,
        timestep=t_norm,
        guidance=guid_arg,
        pooled_projections=cond.pooled.to(device=x_t.device, dtype=x_t.dtype),
        encoder_hidden_states=cond.tokens.to(device=x_t.device, dtype=x_t.dtype),
        txt_ids=cond.extras["txt_ids"].to(device=x_t.device, dtype=x_t.dtype),
        img_ids=cond.extras["img_ids"].to(device=x_t.device, dtype=x_t.dtype),
        return_dict=False,
    )[0]


def run(backbone: Any, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Train Mosaic bi-level FLUX LoRA and emit both PEFT adapter and merged delta."""
    if not spec.erase:
        raise ValueError("Mosaic requires at least one erase concept in spec.erase.")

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

    orig_dtype = backbone.transformer.dtype
    work_dtype = orig_dtype
    if backbone.device.type == "cpu" and orig_dtype != torch.float32:
        backbone.transformer.to(dtype=torch.float32)
        work_dtype = torch.float32

    before_cpu = snapshot_parameters_cpu(backbone)

    backbone.transformer.eval()
    backbone.transformer.requires_grad_(False)
    peft_tr = attach_peft_lora(
        backbone.transformer,
        target_modules=list(hp.target_modules),
        rank=hp.lora_rank,
        lora_alpha=hp.lora_alpha,
        init_lora_weights="gaussian",
    )
    use_gc = (
        hp.gradient_checkpointing
        if hp.gradient_checkpointing is not None
        else backbone.device.type != "cpu"
    )
    if use_gc and hasattr(peft_tr, "enable_gradient_checkpointing"):
        peft_tr.enable_gradient_checkpointing()
    backbone.transformer = peft_tr
    lora_params = [p for p in peft_tr.parameters() if p.requires_grad]
    if not lora_params:
        raise RuntimeError(f"Mosaic LoRA matched 0 parameters for target_modules={hp.target_modules}")

    shape, img_ids = backbone.default_packed_latent_shape(1)

    def _enc_single(prompt: str) -> TextCond:
        c = backbone.encode([prompt], grad=False)
        return TextCond(
            tokens=c.tokens.detach().to(device=backbone.device, dtype=work_dtype),
            pooled=c.pooled.detach().to(device=backbone.device, dtype=work_dtype),
            mask=c.mask.detach(),
            eot_index=c.eot_index.detach(),
            extras={
                "txt_ids": c.extras["txt_ids"].detach().to(device=backbone.device, dtype=work_dtype),
                "img_ids": img_ids.to(device=backbone.device, dtype=work_dtype),
            },
        )

    anchor_str = (
        spec.anchor.strip()
        if isinstance(spec.anchor, str) and spec.anchor.strip()
        else (spec.anchor[0].strip() if isinstance(spec.anchor, list) and spec.anchor else "a person")
    )
    irr_prompts = list(spec.preserve) if spec.preserve else ["a scenic landscape", "a wooden table"]

    erase_conds = [_enc_single(p) for p in spec.erase]
    syn_conds = [_enc_single(f"depiction of {p}") for p in spec.erase]
    anchor_cond = _enc_single(anchor_str)
    irr_conds = [_enc_single(p) for p in irr_prompts]

    offloaded_mods: list[nn.Module] = []
    if backbone.device.type != "cpu":
        for mod in (*backbone.text_encoders(), getattr(backbone, "vae", None)):
            if mod is not None:
                mod.to("cpu")
                offloaded_mods.append(mod)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    sched = FlowMatchEulerDiscreteScheduler.from_config(backbone.scheduler.config)
    set_flux_scheduler_timesteps(sched, int(hp.sampling_steps), backbone.device, image_seq_len=shape[1])
    num_train_t = int(getattr(sched.config, "num_train_timesteps", 1000))

    opt = torch.optim.AdamW(lora_params, lr=float(hp.lr))
    rng = random.Random(spec.seed)
    gen = torch.Generator("cpu").manual_seed(spec.seed)
    losses: list[float] = []

    try:
        for step in range(int(hp.steps)):
            c_idx = step % len(erase_conds)
            e_cond = erase_conds[c_idx]
            s_cond = syn_conds[c_idx]
            t_val = sched.timesteps[rng.randrange(len(sched.timesteps))].to(device=backbone.device, dtype=work_dtype)

            x0 = torch.randn(shape, generator=gen, dtype=work_dtype).to(backbone.device)
            noise = torch.randn(shape, generator=gen, dtype=work_dtype).to(backbone.device)
            x_t = backbone.add_noise(x0, noise, t_val).to(dtype=work_dtype)

            opt.zero_grad(set_to_none=True)
            if step % 2 == 0:
                # Upper bi-level step: negative-guidance ESD velocity + attention deactivation
                peft_tr.eval()
                with torch.no_grad():
                    with peft_tr.disable_adapter():
                        v_0 = _predict_flux(peft_tr, x_t, t_val, anchor_cond, hp.guidance_scale, num_train_t)
                        v_p = _predict_flux(peft_tr, x_t, t_val, e_cond, hp.guidance_scale, num_train_t)

                peft_tr.train()
                with torch.enable_grad():
                    with capture_flux_cross_attention(peft_tr) as attn_maps:
                        v_n = _predict_flux(peft_tr, x_t, t_val, e_cond, hp.guidance_scale, num_train_t)
                        target_v = negative_guidance_target(
                            v_0.float(), v_p.float(), eta=hp.negative_guidance
                        ).detach()
                        l_esd = F.mse_loss(v_n.float(), target_v)
                        l_attn = compute_flux_attn_deactivation(attn_maps, e_cond.mask)
                        loss = float(hp.lamb_esd) * l_esd + float(hp.lamb_attn) * l_attn
                        loss.backward()
                        attn_maps.clear()
            else:
                # Lower bi-level step: prior flow matching + InfoNCE attention steering
                p_cond = irr_conds[step % len(irr_conds)]
                peft_tr.eval()
                with torch.no_grad():
                    with capture_flux_cross_attention(peft_tr) as neg_maps:
                        _ = _predict_flux(peft_tr, x_t, t_val, s_cond, hp.guidance_scale, num_train_t)
                    neg_prof = _attn_profile_from_maps(neg_maps, s_cond.mask).detach()
                    neg_maps.clear()
                    irr_profs: list[torch.Tensor] = []
                    for ic in irr_conds:
                        with capture_flux_cross_attention(peft_tr) as irr_maps:
                            _ = _predict_flux(peft_tr, x_t, t_val, ic, hp.guidance_scale, num_train_t)
                        irr_profs.append(_attn_profile_from_maps(irr_maps, ic.mask).detach())
                        irr_maps.clear()

                peft_tr.train()
                with torch.enable_grad():
                    with capture_flux_cross_attention(peft_tr) as stu_maps:
                        v_pres = _predict_flux(peft_tr, x_t, t_val, p_cond, hp.guidance_scale, num_train_t)
                        stu_prof = _attn_profile_from_maps(stu_maps, p_cond.mask)
                        target_fm = (noise - x0).float().detach()
                        l_prior = F.mse_loss(v_pres.float(), target_fm)
                        l_infonce = calculate_steer_loss(
                            stu_prof,
                            neg_prof,
                            irr_profs,
                            temperature=hp.temperature,
                        )
                        loss = float(hp.lamb_prior) * l_prior + float(hp.lamb_infonce) * l_infonce
                        loss.backward()
                        stu_maps.clear()

            if hp.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(lora_params, float(hp.max_grad_norm))
            opt.step()
            losses.append(float(loss.detach().item()))
    finally:
        if use_gc and hasattr(peft_tr, "disable_gradient_checkpointing"):
            peft_tr.disable_gradient_checkpointing()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for mod in offloaded_mods:
            mod.to(backbone.device)

    lora_sd, lora_cfg = extract_peft_lora_artifacts(peft_tr)
    merged_tr, edited_keys = merge_and_unload_peft_lora(peft_tr, before_cpu, prefix="transformer.")
    backbone.transformer = merged_tr
    backbone.transformer.eval()
    edit_summary = summarize_parameter_edits(before_cpu, backbone, edited_keys)
    if backbone.transformer.dtype != orig_dtype:
        backbone.transformer.to(dtype=orig_dtype)

    wall_s = time.perf_counter() - t0
    logger.info(
        "Mosaic complete | steps=%d final_loss=%.6f edited=%d lora=%d",
        hp.steps,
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
            "wall_s": round(wall_s, 4),
            **edit_summary,
        },
    }
