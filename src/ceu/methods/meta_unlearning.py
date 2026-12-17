# MIT License — Copyright (c) 2026 CEUniverse authors
"""Meta-Unlearning (Preventing Relearning Unlearned Concepts via Bi-Level Meta-Gradients).

Clean-room reimplementation of Meta-Unlearning (Gao et al., ICCV 2025, ``arXiv:2410.12777``,
``github.com/sail-sg/meta-unlearning``) combining primary negative-guidance ESD
unlearning with first-order bi-level meta-gradients across in-memory harmful (``hrm``),
target-retain (``tgt``), and irrelevant-retain (``irt``) latent pools to resist
downstream fine-tuning relearning.
"""
from __future__ import annotations

import copy
import logging
import random
import time
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import Backbone, TextCond
from ceu.ops.params import clone_frozen_unet, configure_trainable_params
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching Meta-Unlearning (``arXiv:2410.12777``)."""

    model_config = ConfigDict(extra="forbid")

    steps: int = Field(default=30, ge=1)
    lr: float = Field(default=1e-5, gt=0.0)
    inner_lr: float = Field(default=1e-5, gt=0.0)
    negative_guidance: float = Field(default=1.0, ge=0.0)
    gamma1_irt: float = Field(default=0.1, ge=0.0)
    gamma1_tgt: float = Field(default=0.1, ge=0.0)
    gamma2_hrm: float = Field(default=0.1, ge=0.0)
    gamma2_tgt: float = Field(default=0.05, ge=0.0)
    gamma2_irt: float = Field(default=0.05, ge=0.0)
    selector: Literal["xattn", "noxattn", "full"] = "xattn"
    pool_size: int = Field(default=2, ge=1)  # images per set (official: 30)
    batch_size: int = Field(default=10, ge=1)
    micro_batch: int = Field(default=5, ge=1)  # splits a batch to save memory; gradients do not change
    weight_decay: float = Field(default=1e-4, ge=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    ddim_steps: int = Field(default=10, ge=2)
    pool_guidance: float = Field(default=7.5, ge=0.0)
    pool_negative_prompt: str = ""


def _select_raw_unet_params(unet: nn.Module, selector: Literal["xattn", "noxattn", "full"]) -> tuple[list[str], list[nn.Parameter]]:
    names: list[str] = []
    params: list[nn.Parameter] = []
    excluded = ("time_embedding.", "conv_norm_out.", "conv_out.")
    for name, p in unet.named_parameters():
        if selector == "xattn" and (".attn2." in name or name.startswith("attn2.")):
            names.append(name)
            params.append(p)
        elif selector == "noxattn" and not (".attn2." in name or name.startswith("attn2.") or name.startswith(excluded)):
            names.append(name)
            params.append(p)
        elif selector == "full":
            names.append(name)
            params.append(p)
    return names, params


def add_denoise_grads(
    backbone: Backbone,
    unet: nn.Module,
    params: list[nn.Parameter],
    latents: torch.Tensor,
    tokens: torch.Tensor,
    into: list[torch.Tensor],
    coef: float,
    micro_batch: int,
) -> None:
    """Add ``coef`` times the gradient of the batch's denoising loss to ``into``."""
    n = latents.shape[0]
    noise = torch.randn_like(latents)
    n_ts = int(backbone._ddpm_scheduler.config.num_train_timesteps)
    ts = torch.randint(0, n_ts, (n,), device=latents.device)
    noisy = backbone.add_noise(latents, noise, ts)
    for i in range(0, n, micro_batch):
        sl = slice(i, i + micro_batch)
        with torch.enable_grad():
            pred = unet(noisy[sl], ts[sl], encoder_hidden_states=tokens[sl]).sample
            loss = F.mse_loss(pred.float(), noise[sl].float()) * (pred.shape[0] / n)
        for acc, g in zip(into, torch.autograd.grad(loss, params, allow_unused=True)):
            if g is not None:
                acc.add_(g, alpha=coef)


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Run Meta-Unlearning alternating ESD unlearning and 1-step relearning resistance."""
    if not spec.erase:
        raise ValueError("Meta-Unlearning requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)

    # Freeze teacher copy on device BEFORE mutating student UNet
    unet_teacher = copy.deepcopy(backbone.unet).eval()
    unet_teacher.requires_grad_(False)
    for p in backbone.text_encoder.parameters():
        p.requires_grad_(False)

    edited_keys, params = configure_trainable_params(backbone, hp.selector)

    opt = torch.optim.AdamW(params, lr=float(hp.lr), weight_decay=float(hp.weight_decay))
    sched = DDIMScheduler.from_config(backbone.scheduler.config)
    sched.set_timesteps(int(hp.ddim_steps), device=backbone.device)

    anchor_prompt = (
        spec.anchor.strip()
        if isinstance(spec.anchor, str) and spec.anchor.strip()
        else (spec.anchor[0].strip() if isinstance(spec.anchor, list) and spec.anchor else "a neutral object")
    )
    irt_prompts = list(spec.preserve) if spec.preserve else ["a scenic landscape", "a wooden chair"]

    uncond = backbone.encode([""], grad=False)
    hrm_conds = [backbone.encode([c], grad=False) for c in spec.erase]
    tgt_conds = [backbone.encode([anchor_prompt], grad=False)]
    irt_conds = [backbone.encode([p], grad=False) for p in irt_prompts]

    in_ch = int(getattr(backbone.unet.config, "in_channels", 4))
    hw = int(getattr(backbone.unet.config, "sample_size", 64))

    # Sets generated by the frozen model, as finished latents. The harmful set has a train split (relearning step) and a
    # held-out split (meta loss), as in the official code.
    pool_neg = backbone.encode([hp.pool_negative_prompt], grad=False)

    def make_pool(conds: list[TextCond], offset: int) -> tuple[torch.Tensor, torch.Tensor]:
        picked = [conds[i % len(conds)] for i in range(int(hp.pool_size))]
        latents = [
            backbone.denoise_to(
                hp.ddim_steps, c, seed=spec.seed + offset + i, n_steps=hp.ddim_steps,
                guidance_scale=float(hp.pool_guidance), uncond=pool_neg,
            )
            for i, c in enumerate(picked)
        ]
        return torch.cat(latents), torch.cat([c.tokens for c in picked])

    hrm_train, hrm_test = make_pool(hrm_conds, 0), make_pool(hrm_conds, 10_000)
    tgt_test, irt_test = make_pool(tgt_conds, 20_000), make_pool(irt_conds, 30_000)

    def batches(pool: tuple[torch.Tensor, torch.Tensor]) -> Any:
        return zip(*(x.split(int(hp.batch_size)) for x in pool))

    losses: list[float] = []
    backbone.unet.train()

    for step in range(int(hp.steps)):
        c_idx = step % len(hrm_conds)
        h_cond = hrm_conds[c_idx]

        # 1) Primary ESD negative-guidance step
        t_idx = int(torch.randint(0, len(sched.timesteps), (1,)).item())
        t = sched.timesteps[t_idx]
        with torch.no_grad():
            if t_idx > 0:
                z_esd = backbone.denoise_to(t_idx, h_cond, seed=spec.seed + 500 + step, n_steps=hp.ddim_steps, guidance_scale=3.0, uncond=uncond)
            else:
                gen = torch.Generator("cpu").manual_seed(spec.seed + 500 + step)
                z_esd = torch.randn((1, in_ch, hw, hw), generator=gen, dtype=backbone.dtype).to(backbone.device)
            e0 = unet_teacher(z_esd, t, encoder_hidden_states=uncond.tokens).sample.detach()
            ep = unet_teacher(z_esd, t, encoder_hidden_states=h_cond.tokens).sample.detach()
            esd_target = e0 - float(hp.negative_guidance) * (ep - e0)

        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            pred_s = backbone.predict(z_esd, t, h_cond)
            loss_esd = F.mse_loss(pred_s.float(), esd_target.float(), reduction="mean")
            grads_raw = torch.autograd.grad(loss_esd, params, allow_unused=True)
            total = [g.detach().clone() if g is not None else torch.zeros_like(p) for g, p in zip(grads_raw, params)]
        losses.append(float(loss_esd.item()))

        # 2) Simulated relearning on a copy: retain gradients before it, then one epoch on the harmful train split
        task_unet = copy.deepcopy(backbone.unet).train().requires_grad_(True)
        _, task_params = _select_raw_unet_params(task_unet, hp.selector)

        def add_set(pool: tuple[torch.Tensor, torch.Tensor], coef: float) -> None:
            for x, tok in batches(pool):
                add_denoise_grads(backbone, task_unet, task_params, x, tok, total, coef, hp.micro_batch)

        add_set(irt_test, float(hp.gamma1_irt))
        add_set(tgt_test, float(hp.gamma1_tgt))

        all_params = list(task_unet.parameters())
        inner_opt = torch.optim.AdamW(all_params, lr=float(hp.inner_lr), weight_decay=float(hp.weight_decay))
        for x, tok in batches(hrm_train):
            for p in all_params:
                p.grad = torch.zeros_like(p)
            add_denoise_grads(
                backbone, task_unet, all_params, x, tok, [p.grad for p in all_params], 1.0, hp.micro_batch
            )
            nn.utils.clip_grad_norm_(all_params, float(hp.max_grad_norm))
            inner_opt.step()
        inner_opt.zero_grad(set_to_none=True)
        del inner_opt

        # 3) Meta gradients after relearning, all ascended
        add_set(hrm_test, -float(hp.gamma2_hrm))
        add_set(tgt_test, -float(hp.gamma2_tgt))
        add_set(irt_test, -float(hp.gamma2_irt))
        del task_unet, task_params, all_params

        for p, g in zip(params, total):
            p.grad = g
        nn.utils.clip_grad_norm_(params, float(hp.max_grad_norm))
        opt.step()
        if (step + 1) % 50 == 0:
            logger.info("Meta-Unlearning step %d/%d loss_esd=%.6f", step + 1, hp.steps, losses[-1])

    backbone.unet.eval()
    del unet_teacher
    wall_s = time.perf_counter() - t0
    logger.info(
        "Meta-Unlearning finished | selector=%s params=%d final_loss=%.6f",
        hp.selector,
        len(edited_keys),
        losses[-1] if losses else 0.0,
    )

    return {
        "edited": edited_keys,
        "metrics": {
            "selector": hp.selector,
            "n_edited_params": len(edited_keys),
            "final_esd_loss": losses[-1] if losses else 0.0,
            "wall_s": round(wall_s, 4),
        },
    }
