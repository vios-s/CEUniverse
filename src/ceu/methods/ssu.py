# MIT License — Copyright (c) 2026 CEUniverse authors
"""SSU (Selective Subspace Unlearning for Text-to-Image Diffusion Models), Dubey, Sharma and Kancharla,
Pattern Recognition Letters 207 (2026) 260-265, doi:10.1016/j.patrec.2026.07.006 (no arXiv id).

Ported from github.com/adarsh05062022/SSU-code @1b93616: ``SD/saliency/fisher_mask.py`` (dual Fisher mask),
``SD/ssu_cls.py``, ``SD/ssu_nsfw.py``, ``SD/ssu_multi.py``, ``SD/ssu_food.py`` (masked Nash training, SD 1.4) and
``SDXL/Experiments/nash/{ablation_mask_nsfw,mask_variants_nsfw}.py`` with ``SDXL/train_scripts/dataset.py`` (SDXL).
The repository has no licence file and its README states none. Permission from the authors is pending.

Stage 1: squared gradients of the forget loss (MSE between the UNet's prediction under the concept prompt and, with
the same noise and timestep, under the anchor prompt) and of the retain loss (ordinary denoising MSE) are averaged
over batches; the score ``0.5 Z(F_f / F_r) + 0.5 Z(F_f / std F_f - lambda F_r / std F_r)`` picks the top ``rho`` of
all selected weights. Stage 2: each step, the two gradients restricted to the mask are merged with the Nash
bargaining weights of Eqs. 3-5, clipped to norm 1 and given to Adam; weights outside the mask never move.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import TextCond
from ceu.methods.salun import IMAGE_EXTENSIONS, _image_transform, _resolve_anchors, _resolve_list_prompts
from ceu.ops.params import (
    TrainParamSelector,
    configure_trainable_params,
    snapshot_parameters_cpu,
    summarize_parameter_edits,
)
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": True, "anchor": True}


class HParams(BaseModel):
    """Defaults: ``SD/ssu_cls.py`` (Imagenette class forgetting on SD 1.4)."""

    model_config = ConfigDict(extra="forbid")

    selector: TrainParamSelector = "full"  # upstream --train_method
    beta: float = Field(default=1.0, ge=0.0)  # forget-loss weight; 100 for NSFW
    mask_density: float = Field(default=0.10, gt=0.0, le=1.0)  # rho
    lambda_tradeoff: float = 1.0
    importance_variant: Literal["ratio", "difference", "both"] = "both"
    log_ratio: bool = False  # SDXL scores log F_f - log F_r (both clamped at 1e-10) instead of F_f / (F_r + 1e-10)
    # Forget batches in the Fisher pass: all (class scripts) or min(80, max(1, batches // 3)) (NSFW script).
    fisher_batches: Literal["all", "third_max80"] = "all"
    # None: one retain batch per forget batch, both divided by the forget batch count (SD 1.4).
    # k: a separate retain pass of up to k x forget batches, each divided by its own count (SDXL, k=3).
    retain_fisher_factor: int | None = Field(default=None, ge=1)
    epochs: int = Field(default=1, ge=1)
    batch_size: int = Field(default=8, ge=1)
    lr: float = Field(default=1e-5, gt=0.0)
    max_grad_norm: float = 1.0
    image_size: int = Field(default=256, ge=8)  # training resolution of the images
    prompt_template: str = "an image of a {concept}"

    # Training images: folders (upstream reads Imagenette / Food-101 or SalUn's NSFW folders) or generated here.
    forget_data_dir: str | None = None
    remain_data_dir: str | None = None
    num_forget_images: int = Field(default=800, ge=1)
    num_remain_images: int = Field(default=800, ge=1)
    data_size: int | None = Field(default=None, ge=8)  # generation size; None = backbone default
    data_sampling_steps: int = Field(default=50, ge=1)
    data_guidance_scale: float = 7.5
    data_batch_size: int = Field(default=8, ge=1)


def fisher_mask(
    fisher_f: list[torch.Tensor],
    fisher_r: list[torch.Tensor],
    density: float,
    lambda_tradeoff: float = 1.0,
    variant: str = "both",
    log_ratio: bool = False,
) -> list[torch.Tensor]:
    """Eqs. 10-14: boolean masks, one per tensor, holding the top ``density`` of the combined score."""
    f = torch.cat([x.reshape(-1) for x in fisher_f])
    r = torch.cat([x.reshape(-1) for x in fisher_r])
    if log_ratio:  # SDXL mask_variants_nsfw.py
        f, r = f.clamp(min=1e-10), r.clamp(min=1e-10)
        ratio = torch.log(f) - torch.log(r)
    else:
        ratio = f / (r + 1e-10)
    diff = f / f.std().clamp(min=1e-10) - lambda_tradeoff * (r / r.std().clamp(min=1e-10))

    def z(x: torch.Tensor) -> torch.Tensor:
        return (x - x.mean()) / x.std().clamp(min=1e-10)

    score = z(ratio) if variant == "ratio" else z(diff) if variant == "difference" else 0.5 * z(ratio) + 0.5 * z(diff)
    flat = torch.zeros(score.numel(), dtype=torch.bool, device=score.device)
    flat[torch.topk(score, max(1, int(density * score.numel()))).indices] = True
    return list(flat.split([x.numel() for x in fisher_f]))  # flat views, reshaped by the caller


def nash_update(
    grads_r: list[torch.Tensor], grads_f: list[torch.Tensor], masks: list[torch.Tensor], eps: float = 1e-8
) -> tuple[list[torch.Tensor], dict[str, float]]:
    """Eqs. 3-5 and 15-17 on the masked subspace: ``alpha_r g_r + alpha_f g_f`` inside the mask, zero outside."""
    gr = [g * m for g, m in zip(grads_r, masks)]
    gf = [g * m for g, m in zip(grads_f, masks)]
    norm_gr = torch.clamp(torch.sqrt(sum((g * g).sum() for g in gr)), min=1e-6)
    norm_gf = torch.clamp(torch.sqrt(sum((g * g).sum() for g in gf)), min=1e-6)
    cos = torch.clamp(sum((a * b).sum() for a, b in zip(gr, gf)) / (norm_gr * norm_gf), -1.0 + eps, 1.0 - eps)
    sin_sq = torch.clamp(1.0 - cos**2, min=0.0)
    if sin_sq < 1e-6:  # nearly collinear: equal weights
        alpha_r, alpha_f = 0.5 / norm_gr, 0.5 / norm_gf
    else:
        alpha_r = (1.0 / norm_gr) * torch.sqrt((1.0 - cos) / (sin_sq + eps))
        alpha_f = (1.0 / norm_gf) * torch.sqrt(sin_sq * (1.0 - cos))
    stats = {"alpha_r": float(alpha_r), "alpha_f": float(alpha_f), "cos": float(cos)}
    return [alpha_r * a + alpha_f * b for a, b in zip(gr, gf)], stats


def _latent_dists(backbone: Any, prompts: list[str], n: int, data_dir: str | None, hp: HParams, seed: int):
    """VAE posterior mean and std of every training image, with the prompt of each image."""
    if data_dir is not None:
        files = sorted(p for p in Path(data_dir).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not files:
            raise FileNotFoundError(f"no images under {data_dir}")
        images = [Image.open(p) for p in files]
        item_prompts = [prompts[0]] * len(images)
    else:  # upstream trains on existing images; generated with the backbone here, as for SalUn
        item_prompts = [prompts[i % len(prompts)] for i in range(n)]
        images = backbone.sample(
            item_prompts, [seed + i for i in range(n)], steps=hp.data_sampling_steps,
            guidance_scale=hp.data_guidance_scale, size=hp.data_size, batch_size=hp.data_batch_size,
        )
    tfm = _image_transform(hp.image_size)
    vae = backbone.vae
    means, stds = [], []
    with torch.no_grad():
        for i in range(0, len(images), hp.data_batch_size):
            pix = torch.stack([tfm(im) for im in images[i : i + hp.data_batch_size]])
            dist = vae.encode(pix.to(backbone.device, vae.dtype)).latent_dist
            means.append(dist.mean.float().cpu())
            stds.append(dist.std.float().cpu())
    return torch.cat(means), torch.cat(stds), item_prompts


def _batches(n: int, size: int, gen: torch.Generator):
    """Endless shuffled batches of indices, reshuffled on every pass (a DataLoader with shuffle=True)."""
    while True:
        perm = torch.randperm(n, generator=gen)
        yield from perm.split(size)


def run(backbone: Any, spec: RunSpec, hp: HParams, log: logging.Logger) -> dict[str, Any]:
    erase = _resolve_list_prompts(spec.erase, hp.prompt_template)
    anchors = _resolve_anchors(erase, spec.anchor, hp.prompt_template)
    remain = _resolve_list_prompts(spec.preserve, hp.prompt_template) if spec.preserve else list(dict.fromkeys(anchors))
    to_anchor = dict(zip(erase, anchors))
    for folder, prompts in ((hp.forget_data_dir, erase), (hp.remain_data_dir, remain)):
        if folder is not None and len(set(prompts)) > 1:
            raise ValueError(f"cannot tell which of {len(set(prompts))} prompts an image in {folder} shows")

    gen = torch.Generator("cpu").manual_seed(spec.seed)
    f_mean, f_std, f_prompts = _latent_dists(backbone, erase, hp.num_forget_images, hp.forget_data_dir, hp, spec.seed)
    r_mean, r_std, r_prompts = _latent_dists(
        backbone, remain, hp.num_remain_images, hp.remain_data_dir, hp, spec.seed + 50_000
    )

    unique = list(dict.fromkeys(erase + anchors + remain))
    cond_all = backbone.encode(unique, grad=False)
    if "time_ids" in cond_all.extras:  # SDXL: the training resolution, as upstream's get_time_ids(image_size)
        cond_all.extras["time_ids"] = backbone.time_ids(len(unique), hp.image_size)
    cond_all = cond_all.map(lambda x: x.float() if x.is_floating_point() else x)
    row = {p: i for i, p in enumerate(unique)}

    def cond(prompts: list[str]) -> TextCond:
        idx = torch.tensor([row[p] for p in prompts], device=cond_all.tokens.device)
        return cond_all.map(lambda x: x[idx])

    dev = backbone.device
    scale = float(backbone.vae.config.scaling_factor)
    n_train_t = int(backbone.scheduler.config.num_train_timesteps)

    def latents(mean: torch.Tensor, std: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """A fresh posterior sample, as LDM's get_input draws on every call."""
        m, s = mean[idx], std[idx]
        return ((m + s * torch.randn(m.shape, generator=gen)) * scale).to(dev)

    def forget_loss(idx: torch.Tensor) -> torch.Tensor:
        """Upstream: MSE(eps(q(x, t, n), t, c_f), eps(q(x', t, n), t, c_anchor).detach()) * beta."""
        prompts = [f_prompts[i] for i in idx.tolist()]
        f_in, p_in = latents(f_mean, f_std, idx), latents(f_mean, f_std, idx)  # two get_input calls
        t = torch.randint(0, n_train_t, (len(idx),), generator=gen).to(dev)
        noise = torch.randn(f_in.shape, generator=gen).to(dev)
        f_out = backbone.predict(backbone.add_noise(f_in, noise, t), t, cond(prompts))
        with torch.no_grad():
            p_out = backbone.predict(backbone.add_noise(p_in, noise, t), t, cond([to_anchor[p] for p in prompts]))
        return F.mse_loss(f_out, p_out) * hp.beta

    def retain_loss(idx: torch.Tensor) -> torch.Tensor:
        """LDM shared_step: plain denoising MSE (l_simple_weight 1, no ELBO term)."""
        x0 = latents(r_mean, r_std, idx)
        t = torch.randint(0, n_train_t, (len(idx),), generator=gen).to(dev)
        noise = torch.randn(x0.shape, generator=gen).to(dev)
        c = cond([r_prompts[i] for i in idx.tolist()])
        return F.mse_loss(backbone.predict(backbone.add_noise(x0, noise, t), t, c), noise)

    orig_dtype = backbone.unet.dtype
    backbone.unet.to(torch.float32)
    keys, params = configure_trainable_params(backbone, hp.selector)
    before = snapshot_parameters_cpu(backbone)
    n_forget, n_remain = len(f_prompts), len(r_prompts)
    steps_per_epoch = math.ceil(n_forget / hp.batch_size)

    # ── Stage 1: dual empirical Fisher mask ──
    max_f = steps_per_epoch if hp.fisher_batches == "all" else min(80, max(1, steps_per_epoch // 3))
    fisher_f = [torch.zeros_like(p) for p in params]
    fisher_r = [torch.zeros_like(p) for p in params]
    f_iter, r_iter = _batches(n_forget, hp.batch_size, gen), _batches(n_remain, hp.batch_size, gen)
    for _ in range(max_f):
        for acc, loss in [(fisher_f, forget_loss(next(f_iter)))] + (
            [(fisher_r, retain_loss(next(r_iter)))] if hp.retain_fisher_factor is None else []
        ):
            for a, g in zip(acc, torch.autograd.grad(loss, params, allow_unused=True)):
                if g is not None:
                    a += g.detach() ** 2
    n_r = max_f
    if hp.retain_fisher_factor is not None:  # SDXL: one pass over the retain loader, without restarting
        n_r = min(math.floor(n_remain / hp.batch_size), max_f * hp.retain_fisher_factor)  # drop_last loader
        perm = torch.randperm(n_remain, generator=gen)
        for b in range(n_r):
            loss = retain_loss(perm[b * hp.batch_size : (b + 1) * hp.batch_size])
            for a, g in zip(fisher_r, torch.autograd.grad(loss, params, allow_unused=True)):
                if g is not None:
                    a += g.detach() ** 2
    masks = fisher_mask(
        [a / max_f for a in fisher_f], [a / max(n_r, 1) for a in fisher_r],
        hp.mask_density, hp.lambda_tradeoff, hp.importance_variant, hp.log_ratio,
    )
    masks = [m.view_as(p) for m, p in zip(masks, params)]
    del fisher_f, fisher_r
    active = sum(int(m.sum()) for m in masks)
    total = sum(m.numel() for m in masks)
    log.info("SSU mask %d/%d (%.4f), Fisher batches %d forget %d retain", active, total, active / total, max_f, n_r)

    # ── Stage 2: masked Nash training ──
    opt = torch.optim.Adam(params, lr=hp.lr)
    losses: list[float] = []
    for epoch in range(hp.epochs):
        r_iter = _batches(n_remain, hp.batch_size, gen)  # upstream: remain_iter = iter(remain_dl) every epoch
        for step, f_idx in enumerate(torch.randperm(n_forget, generator=gen).split(hp.batch_size)):
            loss_r = retain_loss(next(r_iter))
            loss_u = forget_loss(f_idx)
            opt.zero_grad(set_to_none=True)
            g_r = torch.autograd.grad(loss_r, params, allow_unused=True)
            g_f = torch.autograd.grad(loss_u, params, allow_unused=True)
            zeros = [torch.zeros_like(p) for p in params]
            update, stats = nash_update(
                [g if g is not None else z for g, z in zip(g_r, zeros)],
                [g if g is not None else z for g, z in zip(g_f, zeros)],
                masks,
            )
            for p, u in zip(params, update):
                p.grad = u
            torch.nn.utils.clip_grad_norm_(params, hp.max_grad_norm)
            opt.step()
            losses.append(float(loss_r + loss_u))
            if step % 20 == 0:
                log.info(
                    "SSU epoch %d step %d loss_r=%.4f loss_u=%.4f alpha_r=%.4f alpha_f=%.4f cos=%.4f",
                    epoch + 1, step, float(loss_r), float(loss_u), stats["alpha_r"], stats["alpha_f"], stats["cos"],
                )

    backbone.unet.eval()
    backbone.unet.requires_grad_(False)
    edits = summarize_parameter_edits(before, backbone, keys)
    outside = max(
        float(((p.detach().cpu() - before[k]) * ~m.cpu()).abs().max()) for k, p, m in zip(keys, params, masks)
    )
    backbone.unet.to(orig_dtype)
    return {
        "edited": keys,
        "metrics": {
            "n_steps": len(losses),
            "loss_first": losses[0],
            "loss_last": losses[-1],
            "mask_active": active,
            "mask_fraction": round(active / total, 6),
            "max_masked_out_abs_diff": outside,
            **edits,
        },
    }
