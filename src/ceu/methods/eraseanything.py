# MIT License — Copyright (c) 2026 CEUniverse authors
"""EraseAnything (Enabling Concept Erasure in Rectified Flow Transformers).

Clean-room reimplementation of EraseAnything (Gao et al., ICML 2025,
``arXiv:2412.20413``, ``github.com/tomguluson92/EraseAnything``, BSD-3-Clause)
attaching PEFT LoRA adapters on FLUX dual-stream query/key projections
(``to_q``, ``to_k``, ``add_q_proj``, ``add_k_proj``) and optimizing rectified-flow
negative-guidance velocity alignment, dual-stream attention-map suppression,
preserve-concept teacher anchoring, and optional bi-level prompt-embedding
perturbation.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any, Literal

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
from ceu.ops.params import (
    snapshot_parameters_cpu,
    summarize_parameter_edits,
)
from ceu.ops.targets import negative_guidance_target
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching EraseAnything (``arXiv:2412.20413``)."""

    model_config = ConfigDict(extra="forbid")

    lora_rank: int = Field(default=8, ge=1)
    lora_alpha: int = Field(default=8, ge=1)
    init_lora_weights: Literal["gaussian", "default"] = "default"
    target_modules: list[str] = Field(
        default_factory=lambda: ["to_q", "to_k", "add_q_proj", "add_k_proj"]
    )
    iterations: int = Field(default=100, ge=1)
    lr: float = Field(default=1e-4, gt=0.0)
    negative_guidance: float = Field(default=1.0, ge=0.0)
    guidance_scale: float = 3.5
    attn_reg_weight: float = Field(default=0.1, ge=0.0)
    preserve_weight: float = Field(default=0.5, ge=0.0)
    adv_steps: int = Field(default=1, ge=0)
    adv_lr: float = Field(default=1e-2, gt=0.0)
    adv_eps: float = Field(default=0.1, ge=0.0)
    sampling_steps: int = Field(default=28, ge=1)
    max_grad_norm: float = Field(default=1.0, ge=0.0)
    gradient_checkpointing: bool | None = None


def _resolve_anchors(spec: RunSpec) -> list[str]:
    if isinstance(spec.anchor, str):
        a = spec.anchor.strip() if spec.anchor.strip() else "a person"
        return [a] * len(spec.erase)
    if len(spec.anchor) == 0:
        return ["a person"] * len(spec.erase)
    if len(spec.anchor) == 1:
        a = spec.anchor[0].strip() if spec.anchor[0].strip() else "a person"
        return [a] * len(spec.erase)
    if len(spec.anchor) == len(spec.erase):
        return [x.strip() if x.strip() else "a person" for x in spec.anchor]
    raise ValueError(
        f"anchor list length ({len(spec.anchor)}) must match erase length ({len(spec.erase)})"
    )


def _predict_flux_model(
    model: nn.Module,
    x_t: torch.Tensor,
    t: torch.Tensor,
    cond: TextCond,
    guidance_scale: float,
    num_train_timesteps: int,
) -> torch.Tensor:
    bs = x_t.shape[0]
    t_vec = t if torch.is_tensor(t) else torch.tensor(t, device=x_t.device, dtype=x_t.dtype)
    t_norm = t_vec.to(device=x_t.device, dtype=x_t.dtype).reshape(-1).expand(bs) / float(
        num_train_timesteps
    )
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


def compute_flux_attention_loss(
    attn_maps: dict[str, torch.Tensor],
    token_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean squared image-to-text attention probability over active target tokens."""
    if not attn_maps:
        return torch.tensor(0.0, device=token_mask.device, dtype=torch.float32)

    # Exclude trailing </s> when >1 active tokens exist; otherwise use all valid tokens
    mask_f = token_mask.to(dtype=torch.float32)
    per_row = []
    for i in range(mask_f.shape[0]):
        row = mask_f[i].clone()
        n_valid = int(row.sum().item())
        if n_valid > 1:
            row[n_valid - 1] = 0.0
        per_row.append(row)
    active = torch.stack(per_row, dim=0)  # [B, L_txt]

    total = torch.tensor(0.0, device=token_mask.device, dtype=torch.float32)
    for probs in attn_maps.values():
        m = active.to(device=probs.device, dtype=probs.dtype).view(probs.shape[0], 1, 1, probs.shape[3])
        denom = (m.sum() * probs.shape[1] * probs.shape[2]).clamp_min(1.0)
        total = total + ((probs * m).pow(2).sum() / denom)
    return total / float(len(attn_maps))


def compute_eraseanything_loss(
    v_student: torch.Tensor,
    v_anchor_teacher: torch.Tensor,
    v_erase_teacher: torch.Tensor,
    attn_maps: dict[str, torch.Tensor],
    erase_mask: torch.Tensor,
    *,
    negative_guidance: float = 1.0,
    attn_reg_weight: float = 0.1,
    v_pres_student: torch.Tensor | None = None,
    v_pres_teacher: torch.Tensor | None = None,
    preserve_weight: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (total, loss_flow, loss_attn, loss_pres) matching EraseAnything objective."""
    target = negative_guidance_target(
        v_anchor_teacher.float(), v_erase_teacher.float(), eta=negative_guidance
    )
    loss_flow = F.mse_loss(v_student.float(), target.detach())
    loss_attn = compute_flux_attention_loss(attn_maps, erase_mask)
    if v_pres_student is not None and v_pres_teacher is not None:
        loss_pres = F.mse_loss(v_pres_student.float(), v_pres_teacher.float().detach())
    else:
        loss_pres = torch.zeros_like(loss_flow)
    total = loss_flow + float(attn_reg_weight) * loss_attn + float(preserve_weight) * loss_pres
    return total, loss_flow, loss_attn, loss_pres


def run(backbone: Any, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Train EraseAnything LoRA on FLUX MMDiT dual-stream q/k and export LoRA + merged delta."""
    if getattr(backbone, "family", None) != "flux_mmdit":
        raise ValueError(
            f"EraseAnything requires a FLUX MMDiT backbone (got family={getattr(backbone, 'family', None)!r})."
        )
    if not spec.erase:
        raise ValueError("EraseAnything requires at least one erase concept in spec.erase.")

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

    init_arg: bool | str = "gaussian" if hp.init_lora_weights == "gaussian" else True
    peft_tr = attach_peft_lora(
        backbone.transformer,
        target_modules=hp.target_modules,
        rank=hp.lora_rank,
        lora_alpha=hp.lora_alpha,
        init_lora_weights=init_arg,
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
        raise RuntimeError(f"EraseAnything LoRA matched 0 parameters for target_modules={hp.target_modules}")

    erase_prompts = list(spec.erase)
    anchor_prompts = _resolve_anchors(spec)
    preserve_prompts = list(spec.preserve) if spec.preserve else []

    shape, img_ids = backbone.default_packed_latent_shape(1)

    def _encode_detached(prompt_list: list[str]) -> list[TextCond]:
        if not prompt_list:
            return []
        c = backbone.encode(prompt_list, grad=False)
        txt_ids = c.extras["txt_ids"].detach().to(device=backbone.device, dtype=work_dtype)
        out: list[TextCond] = []
        for idx in range(len(prompt_list)):
            out.append(
                TextCond(
                    tokens=c.tokens[idx : idx + 1].detach().to(device=backbone.device, dtype=work_dtype),
                    pooled=c.pooled[idx : idx + 1].detach().to(device=backbone.device, dtype=work_dtype),
                    mask=c.mask[idx : idx + 1].detach(),
                    eot_index=c.eot_index[idx : idx + 1].detach(),
                    extras={"txt_ids": txt_ids, "img_ids": img_ids.to(device=backbone.device, dtype=work_dtype)},
                )
            )
        return out

    erase_conds = _encode_detached(erase_prompts)
    anchor_conds = _encode_detached(anchor_prompts)
    preserve_conds = _encode_detached(preserve_prompts)

    # Pre-fetch T5 token embeddings when bi-level perturbation is enabled
    erase_tok_data: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    if hp.adv_steps > 0:
        for p in erase_prompts:
            e_emb, e_ids, e_mask = backbone.token_embeddings([p])
            erase_tok_data.append(
                (
                    e_emb.detach().to(device=backbone.device, dtype=work_dtype),
                    e_ids.detach().to(device=backbone.device),
                    e_mask.detach().to(device=backbone.device),
                )
            )

    offloaded_mods: list[nn.Module] = []
    if backbone.device.type != "cpu" and hp.adv_steps == 0:
        for mod in (*backbone.text_encoders(), getattr(backbone, "vae", None)):
            if mod is not None:
                mod.to("cpu")
                offloaded_mods.append(mod)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    scheduler = FlowMatchEulerDiscreteScheduler.from_config(backbone.scheduler.config)
    set_flux_scheduler_timesteps(scheduler, hp.sampling_steps, backbone.device, image_seq_len=shape[1])
    num_train_t = int(getattr(scheduler.config, "num_train_timesteps", 1000))

    optimizer = torch.optim.AdamW(lora_params, lr=hp.lr, betas=(0.9, 0.999), eps=1e-8)
    rng = random.Random(spec.seed)
    gen = torch.Generator("cpu").manual_seed(spec.seed)

    losses: list[float] = []
    try:
        for step_idx in range(hp.iterations):
            c_idx = 0 if len(erase_prompts) == 1 else rng.randrange(len(erase_prompts))
            t_idx = rng.randrange(len(scheduler.timesteps))
            t_val = scheduler.timesteps[t_idx].to(device=backbone.device, dtype=work_dtype)

            x0 = torch.randn(shape, generator=gen, dtype=work_dtype).to(backbone.device)
            noise = torch.randn(shape, generator=gen, dtype=work_dtype).to(backbone.device)
            x_t = backbone.add_noise(x0, noise, t_val).to(dtype=work_dtype)

            erase_c = erase_conds[c_idx]
            anchor_c = anchor_conds[c_idx]

            peft_tr.eval()
            with torch.no_grad():
                with peft_tr.disable_adapter():
                    v_anchor_t = _predict_flux_model(
                        peft_tr, x_t, t_val, anchor_c, hp.guidance_scale, num_train_t
                    )
                    v_erase_t = _predict_flux_model(
                        peft_tr, x_t, t_val, erase_c, hp.guidance_scale, num_train_t
                    )

            # Bi-level inner adversary: perturb active concept token embeddings to evade erasure
            active_cond = erase_c
            if hp.adv_steps > 0 and hp.adv_eps > 0.0:
                base_emb, t5_ids, t5_mask = erase_tok_data[c_idx]
                active_mask = t5_mask.unsqueeze(-1).to(dtype=work_dtype)
                delta = torch.zeros_like(base_emb, requires_grad=True)
                peft_tr.eval()
                for _adv_it in range(hp.adv_steps):
                    pert_emb = base_emb + delta * active_mask
                    adv_c_raw = backbone.encode_from_embeddings(
                        pert_emb, t5_ids, t5_mask, pooled=erase_c.pooled
                    )
                    adv_c = TextCond(
                        tokens=adv_c_raw.tokens.to(dtype=work_dtype),
                        pooled=erase_c.pooled,
                        mask=t5_mask,
                        eot_index=adv_c_raw.eot_index,
                        extras=erase_c.extras,
                    )
                    v_adv = _predict_flux_model(
                        peft_tr, x_t, t_val, adv_c, hp.guidance_scale, num_train_t
                    )
                    # Adversary minimizes distance back to teacher's unerased prediction
                    inner_loss = F.mse_loss(v_adv.float(), v_erase_t.float())
                    g_delta = torch.autograd.grad(inner_loss, [delta])[0]
                    with torch.no_grad():
                        delta = (delta - hp.adv_lr * g_delta.sign()).clamp(-hp.adv_eps, hp.adv_eps)
                        delta = delta.detach().requires_grad_(True)
                with torch.no_grad():
                    final_raw = backbone.encode_from_embeddings(
                        base_emb + delta * active_mask, t5_ids, t5_mask, pooled=erase_c.pooled
                    )
                    active_cond = TextCond(
                        tokens=final_raw.tokens.detach().to(dtype=work_dtype),
                        pooled=erase_c.pooled,
                        mask=t5_mask,
                        eot_index=final_raw.eot_index.detach(),
                        extras=erase_c.extras,
                    )

            optimizer.zero_grad(set_to_none=True)

            pres_loss_val = 0.0
            if preserve_conds:
                p_cond = preserve_conds[step_idx % len(preserve_conds)]
                with torch.no_grad():
                    with peft_tr.disable_adapter():
                        v_pres_t = _predict_flux_model(
                            peft_tr, x_t, t_val, p_cond, hp.guidance_scale, num_train_t
                        )
                peft_tr.train()
                v_pres_s = _predict_flux_model(
                    peft_tr, x_t, t_val, p_cond, hp.guidance_scale, num_train_t
                )
                l_pres = F.mse_loss(v_pres_s.float(), v_pres_t.float().detach())
                pres_loss_val = float(hp.preserve_weight) * float(l_pres.detach().item())
                if float(hp.preserve_weight) != 0.0:
                    (float(hp.preserve_weight) * l_pres).backward()

            peft_tr.train()
            with capture_flux_cross_attention(peft_tr) as attn_maps:
                v_student = _predict_flux_model(
                    peft_tr, x_t, t_val, active_cond, hp.guidance_scale, num_train_t
                )
                loss_main, _lf, _la, _ = compute_eraseanything_loss(
                    v_student,
                    v_anchor_t,
                    v_erase_t,
                    attn_maps,
                    active_cond.mask,
                    negative_guidance=hp.negative_guidance,
                    attn_reg_weight=hp.attn_reg_weight,
                    v_pres_student=None,
                    v_pres_teacher=None,
                    preserve_weight=0.0,
                )
                loss_main.backward()
                attn_maps.clear()

            if hp.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(lora_params, hp.max_grad_norm)
            optimizer.step()
            losses.append(float(loss_main.detach().item()) + pres_loss_val)
    finally:
        if use_gc and hasattr(peft_tr, "disable_gradient_checkpointing"):
            peft_tr.disable_gradient_checkpointing()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for mod in offloaded_mods:
            mod.to(backbone.device)

    lora_sd, lora_cfg = extract_peft_lora_artifacts(peft_tr)
    merged_tr, edited_keys = merge_and_unload_peft_lora(
        peft_tr, before_cpu, prefix="transformer."
    )
    backbone.transformer = merged_tr
    backbone.transformer.eval()
    edit_summary = summarize_parameter_edits(before_cpu, backbone, edited_keys)
    if backbone.transformer.dtype != orig_dtype:
        backbone.transformer.to(dtype=orig_dtype)

    wall_s = time.perf_counter() - t0
    logger.info(
        "EraseAnything complete | loss %.6f -> %.6f | edited=%d lora=%d",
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
