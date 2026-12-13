# MIT License — Copyright (c) 2026 CEUniverse authors
"""CARE / ReCARE (Normalized Compositional Guidance & Iterative Inversion Unlearning).

Clean-room reimplementation of CARE (ICLR 2026, ``arXiv:2606.24192``,
``github.com/damilab/CARE``, MIT) exporting float64 parallel/orthogonal projection,
``MomentumBuffer``, normalized compositional guidance, optional in-memory
Iterative Textual Inversion, and co-occurring concept retain regularization.
Fixes upstream ``unet.deveice`` typo and removes disk tokenizer mutations.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

from ceu.ops.params import (
    TrainParamSelector,
    clone_frozen_unet,
    configure_trainable_params,
    snapshot_parameters_cpu,
    summarize_parameter_edits,
)
from ceu.ops.targets import cfg_combine, make_esd_ddim_scheduler
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching CARE (``arXiv:2606.24192``)."""

    model_config = ConfigDict(extra="forbid")

    selector: TrainParamSelector = "xattn"
    iterations: int = Field(default=500, ge=1)
    lr: float = Field(default=1e-5, gt=0.0)
    compositional_guidance_scale: float = 3.0
    eta: float = 1.0
    norm_threshold: float = 0.0
    retain_weight: float = Field(default=1.0, ge=0.0)
    ddim_steps: int = Field(default=50, ge=2)
    start_guidance: float = 3.0
    iti_rounds: int = Field(default=1, ge=0)
    ti_steps: int = Field(default=10, ge=1)
    ti_lr: float = Field(default=5e-2, gt=0.0)
    max_grad_norm: float = Field(default=1.0, ge=0.0)


class MomentumBuffer:
    """Running momentum accumulator for CARE compositional noise differences."""

    def __init__(self, momentum: float) -> None:
        self.momentum = float(momentum)
        self.running_average: torch.Tensor | float = 0.0

    def update(self, update_value: torch.Tensor) -> None:
        new_average = self.momentum * self.running_average
        self.running_average = update_value + new_average


def project_parallel_orthogonal(
    v0: torch.Tensor, v1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose ``v0`` into components parallel and orthogonal to ``v1`` in float64."""
    orig_dtype = v0.dtype
    v0_d = v0.to(torch.float64)
    v1_d = v1.to(torch.float64)
    dims = list(range(-min(3, v1_d.ndim), 0))
    v1_norm = F.normalize(v1_d, dim=dims, eps=1e-12)
    v0_parallel = (v0_d * v1_norm).sum(dim=dims, keepdim=True) * v1_norm
    v0_orthogonal = v0_d - v0_parallel
    return v0_parallel.to(orig_dtype), v0_orthogonal.to(orig_dtype)


def normalized_compositional_guidance(
    pred_conds: list[torch.Tensor],
    pred_uncond: torch.Tensor,
    guidance_scales: list[float],
    momentum_buffers: list[MomentumBuffer] | None = None,
    eta: float = 1.0,
    norm_threshold: float = 0.0,
) -> torch.Tensor:
    """Combine positive anchor and negative erase normalized differences cleanly."""
    positive_update = torch.zeros_like(pred_uncond, dtype=torch.float32)
    negative_update = torch.zeros_like(pred_uncond, dtype=torch.float32)
    pos_count = 0
    neg_count = 0

    u_f = pred_uncond.to(torch.float32)
    for i, (pred_cond, g_scale) in enumerate(zip(pred_conds, guidance_scales)):
        c_f = pred_cond.to(torch.float32)
        diff = c_f - u_f
        if momentum_buffers is not None and i < len(momentum_buffers) and momentum_buffers[i] is not None:
            momentum_buffers[i].update(diff)
            diff = momentum_buffers[i].running_average  # type: ignore[assignment]

        if norm_threshold > 0.0:
            dims = list(range(-min(3, diff.ndim), 0))
            diff_norm = diff.norm(p=2, dim=dims, keepdim=True).clamp_min(1e-12)
            scale_factor = torch.minimum(torch.ones_like(diff), float(norm_threshold) / diff_norm)
            diff = diff * scale_factor

        diff_parallel, diff_orthogonal = project_parallel_orthogonal(diff, c_f)
        normalized_update = diff_orthogonal + float(eta) * diff_parallel

        if g_scale > 0.0:
            positive_update = positive_update + (float(g_scale) - 1.0) * normalized_update
            pos_count += 1
        else:
            negative_update = negative_update + (float(g_scale) - 1.0) * normalized_update
            neg_count += 1

    if pos_count > 0:
        positive_update = positive_update / float(pos_count)
    if neg_count > 0:
        negative_update = negative_update / float(neg_count)

    return (u_f + positive_update + negative_update).to(dtype=pred_uncond.dtype)


def compute_care_loss(
    student_neg_pred: torch.Tensor,
    target_compositional: torch.Tensor,
    student_retain_pred: torch.Tensor | None = None,
    teacher_retain_pred: torch.Tensor | None = None,
    *,
    retain_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(total, erase_loss, retain_loss)`` matching CARE Stage-2."""
    erase_loss = F.mse_loss(student_neg_pred.float(), target_compositional.float().detach())
    if student_retain_pred is not None and teacher_retain_pred is not None and retain_weight > 0.0:
        retain_loss = F.mse_loss(student_retain_pred.float(), teacher_retain_pred.float().detach())
    else:
        retain_loss = torch.zeros_like(erase_loss)
    total = erase_loss + float(retain_weight) * retain_loss
    return total, erase_loss, retain_loss


def _mine_in_memory_adv_tokens(
    backbone: Any,
    teacher: nn.Module,
    scheduler: Any,
    *,
    base_prompt: str,
    iti_rounds: int,
    ti_steps: int,
    ti_lr: float,
    gen: torch.Generator,
) -> list[torch.Tensor]:
    """Optimize in-memory adversarial concept token sequences without editing tokenizer vocab."""
    if iti_rounds <= 0:
        return []
    with torch.no_grad():
        tpl_emb, tpl_ids, tpl_mask = backbone.token_embeddings([f"a photo of {base_prompt}"])
        base_cond = backbone.encode([base_prompt], grad=False).tokens.detach().to(torch.float32)

    in_ch = int(teacher.config.in_channels)
    hw = int(teacher.config.sample_size)
    pos = max(1, int(tpl_mask[0].sum().item()) - 2)
    init_vec = tpl_emb[:, pos : pos + 1, :].detach().clone()
    num_train_t = int(getattr(scheduler.config, "num_train_timesteps", 1000))

    adv_conds: list[torch.Tensor] = []
    for _r in range(iti_rounds):
        x0 = torch.randn((1, in_ch, hw, hw), generator=gen, dtype=torch.float32).to(backbone.device)
        vec = nn.Parameter(init_vec.clone().to(device=backbone.device, dtype=torch.float32))
        opt = torch.optim.AdamW([vec], lr=ti_lr)
        for _step in range(ti_steps):
            opt.zero_grad(set_to_none=True)
            t_val = torch.tensor(100, device=backbone.device, dtype=torch.long)
            noise = torch.randn((1, in_ch, hw, hw), generator=gen, dtype=torch.float32).to(backbone.device)
            alpha_t = scheduler.alphas_cumprod.to(device=backbone.device, dtype=torch.float32)[min(t_val.item(), num_train_t - 1)]
            noisy = alpha_t.sqrt() * x0 + (1.0 - alpha_t).sqrt() * noise
            patched = torch.cat([tpl_emb[:, :pos, :].to(backbone.device), vec, tpl_emb[:, pos + 1 :, :].to(backbone.device)], dim=1)
            cond_seq = backbone.encode_from_embeddings(patched, tpl_ids, tpl_mask).tokens
            pred = teacher(noisy, t_val, encoder_hidden_states=cond_seq).sample
            loss = F.mse_loss(pred.float(), noise.float())
            loss.backward()
            opt.step()
        with torch.no_grad():
            patched = torch.cat([tpl_emb[:, :pos, :].to(backbone.device), vec.detach(), tpl_emb[:, pos + 1 :, :].to(backbone.device)], dim=1)
            adv_tok = backbone.encode_from_embeddings(patched, tpl_ids, tpl_mask).tokens.detach().to(torch.float32)
            # Keep clean blend anchored to CLIP dimensionality
            adv_conds.append(0.5 * adv_tok + 0.5 * base_cond)
    return adv_conds


def run(backbone: Any, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Run CARE two-stage compositional unlearning on SD UNet."""
    if not spec.erase:
        raise ValueError("CARE requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)

    orig_dtype = backbone.unet.dtype
    if orig_dtype != torch.float32:
        backbone.unet.to(dtype=torch.float32)

    teacher = clone_frozen_unet(backbone)
    selected_keys, params = configure_trainable_params(backbone, hp.selector)
    before_cpu = snapshot_parameters_cpu(backbone)
    student = backbone.unet

    scheduler = make_esd_ddim_scheduler(
        backbone.scheduler.config,
        sampling_steps=hp.ddim_steps,
        device=backbone.device,
    )
    num_train_t = int(getattr(backbone.scheduler.config, "num_train_timesteps", 1000))

    erase_prompts = list(spec.erase)
    anchor_prompts = (
        [spec.anchor.strip()]
        if isinstance(spec.anchor, str) and spec.anchor.strip()
        else (list(spec.anchor) if isinstance(spec.anchor, list) and any(x.strip() for x in spec.anchor) else ["a photo of a scene"])
    )
    retain_prompts = list(spec.preserve) if spec.preserve else ["a photo of an object"]

    gen = torch.Generator("cpu").manual_seed(spec.seed)
    adv_tokens = _mine_in_memory_adv_tokens(
        backbone,
        teacher,
        scheduler,
        base_prompt=erase_prompts[0],
        iti_rounds=hp.iti_rounds,
        ti_steps=hp.ti_steps,
        ti_lr=hp.ti_lr,
        gen=gen,
    )

    unique_prompts = list(dict.fromkeys([""] + erase_prompts + anchor_prompts + retain_prompts))
    cond_all = backbone.encode(unique_prompts, grad=False).tokens.to(
        device=backbone.device, dtype=torch.float32
    )
    tok_map = {txt: cond_all[i : i + 1].detach() for i, txt in enumerate(unique_prompts)}
    emb_0 = tok_map[""]
    neg_conds = [tok_map[e] for e in erase_prompts] + adv_tokens

    optimizer = torch.optim.AdamW(params, lr=hp.lr)
    rng = random.Random(spec.seed)
    in_ch = int(student.config.in_channels)
    hw = int(student.config.sample_size)
    losses: list[float] = []

    try:
        for _step in range(hp.iterations):
            target_idx = rng.randrange(len(neg_conds))
            target_emb = neg_conds[target_idx]
            anc_emb = tok_map[rng.choice(anchor_prompts)]
            ret_emb = tok_map[rng.choice(retain_prompts)]

            step_i = rng.randrange(1, max(2, hp.ddim_steps - 1))
            z_T = torch.randn((1, in_ch, hw, hw), generator=gen, dtype=torch.float32).to(backbone.device)
            z_T = z_T * float(scheduler.init_noise_sigma)

            with torch.no_grad():
                scheduler.set_timesteps(hp.ddim_steps, device=backbone.device)
                student.eval()
                cur = z_T
                pair = torch.cat([emb_0, target_emb], dim=0)
                for ts in scheduler.timesteps[:step_i]:
                    lat_in = scheduler.scale_model_input(cur.repeat(2, 1, 1, 1), ts)
                    nu, nc = student(lat_in, ts, encoder_hidden_states=pair).sample.chunk(2)
                    cur = scheduler.step(cfg_combine(nu, nc, hp.start_guidance), ts, cur, eta=0.0).prev_sample
                latent_t = cur

                t_idx = min(num_train_t - 1, max(0, int(round(step_i * num_train_t / hp.ddim_steps))))
                ts_train = torch.tensor(t_idx, device=backbone.device, dtype=torch.long)

                neutral_pred = teacher(latent_t, ts_train, encoder_hidden_states=emb_0).sample
                neg_preds = [teacher(latent_t, ts_train, encoder_hidden_states=ne).sample for ne in neg_conds]
                anc_pred = teacher(latent_t, ts_train, encoder_hidden_states=anc_emb).sample
                ret_ref = teacher(latent_t, ts_train, encoder_hidden_states=ret_emb).sample

                scales = [-hp.compositional_guidance_scale] * len(neg_preds) + [hp.compositional_guidance_scale]
                comp_target = normalized_compositional_guidance(
                    neg_preds + [anc_pred],
                    neutral_pred,
                    scales,
                    eta=hp.eta,
                    norm_threshold=hp.norm_threshold,
                )

            student.train()
            optimizer.zero_grad(set_to_none=True)
            s_neg = student(latent_t, ts_train, encoder_hidden_states=target_emb).sample
            s_ret = student(latent_t, ts_train, encoder_hidden_states=ret_emb).sample
            loss, _le, _lr = compute_care_loss(
                s_neg, comp_target, s_ret, ret_ref, retain_weight=hp.retain_weight
            )
            loss.backward()
            if hp.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(params, hp.max_grad_norm)
            optimizer.step()
            losses.append(float(loss.detach().item()))
    finally:
        student.eval()
        student.requires_grad_(False)
        del teacher

    edit_summary = summarize_parameter_edits(before_cpu, backbone, selected_keys)
    if orig_dtype != torch.float32:
        backbone.unet.to(dtype=orig_dtype)

    wall_s = time.perf_counter() - t0
    logger.info("CARE complete | loss %.6f -> %.6f | adv_tokens=%d", losses[0], losses[-1], len(adv_tokens))
    return {
        "edited": selected_keys,
        "metrics": {
            "loss_initial": losses[0],
            "loss_final": losses[-1],
            "n_adv_tokens": len(adv_tokens),
            "wall_s": wall_s,
            **edit_summary,
        },
    }
