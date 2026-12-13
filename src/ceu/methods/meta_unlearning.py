# MIT License — Copyright (c) 2026 CEUniverse authors
"""Meta-Unlearning (Preventing Relearning Unlearned Concepts via Bi-Level Meta-Gradients).

Clean-room reimplementation of Meta-Unlearning (Gao et al., 2024, ``arXiv:2410.12777``,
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
    pool_size: int = Field(default=2, ge=1)
    ddim_steps: int = Field(default=10, ge=2)


def combine_meta_gradients(
    g_unlearn: list[torch.Tensor],
    g1_irt: list[torch.Tensor],
    g1_tgt: list[torch.Tensor],
    g2_hrm: list[torch.Tensor],
    g2_tgt: list[torch.Tensor],
    g2_irt: list[torch.Tensor],
    *,
    gamma1_irt: float,
    gamma1_tgt: float,
    gamma2_hrm: float,
    gamma2_tgt: float,
    gamma2_irt: float,
) -> list[torch.Tensor]:
    """Combine primary ESD gradient with pre- and post-relearning retain meta-gradients."""
    out: list[torch.Tensor] = []
    for gu, g1i, g1t, g2h, g2t, g2i in zip(g_unlearn, g1_irt, g1_tgt, g2_hrm, g2_tgt, g2_irt):
        g = (
            gu
            + float(gamma1_irt) * g1i
            + float(gamma1_tgt) * g1t
            - float(gamma2_hrm) * g2h
            - float(gamma2_tgt) * g2t
            - float(gamma2_irt) * g2i
        )
        out.append(g)
    return out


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
def _denoise_grad_on_batch(
    backbone: Backbone,
    unet_mod: nn.Module,
    params: list[nn.Parameter],
    latents: torch.Tensor,
    cond: TextCond,
    timestep: torch.Tensor,
    noise: torch.Tensor,
) -> list[torch.Tensor]:
    for p in params:
        if p.grad is not None:
            p.grad.zero_()
    noisy = backbone.add_noise(latents, noise, timestep)
    pred = unet_mod(noisy, timestep, encoder_hidden_states=cond.tokens).sample
    loss = F.mse_loss(pred.float(), noise.float(), reduction="mean")
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return [g.detach().clone() if g is not None else torch.zeros_like(p) for g, p in zip(grads, params)]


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

    opt = torch.optim.AdamW(params, lr=float(hp.lr))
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
    tgt_cond = backbone.encode([anchor_prompt], grad=False)
    irt_conds = [backbone.encode([p], grad=False) for p in irt_prompts]

    in_ch = int(getattr(backbone.unet.config, "in_channels", 4))
    hw = int(getattr(backbone.unet.config, "sample_size", 64))

    # Synthesize compact in-memory latent pools using teacher UNet (zero external disk data)
    hrm_pool = [
        backbone.denoise_to(max(1, hp.ddim_steps // 2), hrm_conds[i % len(hrm_conds)], seed=spec.seed + i, n_steps=hp.ddim_steps, guidance_scale=5.0, uncond=uncond).detach()
        for i in range(int(hp.pool_size))
    ]
    tgt_pool = [
        backbone.denoise_to(max(1, hp.ddim_steps // 2), tgt_cond, seed=spec.seed + 100 + i, n_steps=hp.ddim_steps, guidance_scale=5.0, uncond=uncond).detach()
        for i in range(int(hp.pool_size))
    ]
    irt_pool = [
        backbone.denoise_to(max(1, hp.ddim_steps // 2), irt_conds[i % len(irt_conds)], seed=spec.seed + 200 + i, n_steps=hp.ddim_steps, guidance_scale=5.0, uncond=uncond).detach()
        for i in range(int(hp.pool_size))
    ]

    losses: list[float] = []
    n_train_ts = int(getattr(backbone._ddpm_scheduler.config, "num_train_timesteps", 1000))
    backbone.unet.train()

    for step in range(int(hp.steps)):
        c_idx = step % len(hrm_conds)
        h_cond = hrm_conds[c_idx]
        irt_c = irt_conds[step % len(irt_conds)]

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
            g_unlearn_raw = torch.autograd.grad(loss_esd, params, allow_unused=True)
            g_unlearn = [g.detach().clone() if g is not None else torch.zeros_like(p) for g, p in zip(g_unlearn_raw, params)]
        losses.append(float(loss_esd.item()))

        # 2) Pre-relearning retain gradients + 1-step simulated adversarial relearning on cloned UNet
        z_hrm = hrm_pool[step % len(hrm_pool)]
        z_tgt = tgt_pool[step % len(tgt_pool)]
        z_irt = irt_pool[step % len(irt_pool)]
        ts_hrm = torch.randint(0, n_train_ts, (1,), device=backbone.device, dtype=torch.long)
        ts_tgt = torch.randint(0, n_train_ts, (1,), device=backbone.device, dtype=torch.long)
        ts_irt = torch.randint(0, n_train_ts, (1,), device=backbone.device, dtype=torch.long)
        n_hrm = torch.randn_like(z_hrm)
        n_tgt = torch.randn_like(z_tgt)
        n_irt = torch.randn_like(z_irt)

        task_unet = copy.deepcopy(backbone.unet).train()
        task_names, task_params = _select_raw_unet_params(task_unet, hp.selector)
        task_set = set(task_names)
        for tn, tp in task_unet.named_parameters():
            tp.requires_grad_(tn in task_set)
        all_task_params = list(task_unet.parameters())

        with torch.enable_grad():
            g1_irt = _denoise_grad_on_batch(backbone, task_unet, task_params, z_irt, irt_c, ts_irt, n_irt)
            g1_tgt = _denoise_grad_on_batch(backbone, task_unet, task_params, z_tgt, tgt_cond, ts_tgt, n_tgt)

            # Simulate 1 inner relearning step on hrm
            for p_all in all_task_params:
                p_all.requires_grad_(True)
            noisy_h = backbone.add_noise(z_hrm, n_hrm, ts_hrm)
            pred_h_in = task_unet(noisy_h, ts_hrm, encoder_hidden_states=h_cond.tokens).sample
            loss_h_in = F.mse_loss(pred_h_in.float(), n_hrm.float(), reduction="mean")
            inner_grads = torch.autograd.grad(loss_h_in, all_task_params, allow_unused=True)
            with torch.no_grad():
                for tp_all, ig in zip(all_task_params, inner_grads):
                    if ig is not None:
                        tp_all.add_(-float(hp.inner_lr) * ig.detach())
            for tn, tp in task_unet.named_parameters():
                tp.requires_grad_(tn in task_set)

            # 3) Post-relearning contrast gradients
            g2_hrm = _denoise_grad_on_batch(backbone, task_unet, task_params, z_hrm, h_cond, ts_hrm, n_hrm)
            g2_tgt = _denoise_grad_on_batch(backbone, task_unet, task_params, z_tgt, tgt_cond, ts_tgt, n_tgt)
            g2_irt = _denoise_grad_on_batch(backbone, task_unet, task_params, z_irt, irt_c, ts_irt, n_irt)

        del task_unet, task_params, all_task_params

        merged_grads = combine_meta_gradients(
            g_unlearn,
            g1_irt,
            g1_tgt,
            g2_hrm,
            g2_tgt,
            g2_irt,
            gamma1_irt=hp.gamma1_irt,
            gamma1_tgt=hp.gamma1_tgt,
            gamma2_hrm=hp.gamma2_hrm,
            gamma2_tgt=hp.gamma2_tgt,
            gamma2_irt=hp.gamma2_irt,
        )
        for p, g in zip(params, merged_grads):
            p.grad = g
        opt.step()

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
