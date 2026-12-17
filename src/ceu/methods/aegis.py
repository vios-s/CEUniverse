# MIT License — Copyright (c) 2026 CEUniverse authors
"""AEGIS (Adversarial Target-Guided Retention-Data-Free Robust Concept Erasure).

Clean-room port of AEGIS (Li et al., ICLR 2026, arXiv:2602.06771; upstream
``third_party/AEGIS/train-scripts/AEGIS.py`` — CC-BY-4.0) from CompVis ``ldm``
to ``diffusers`` ``SDUNetBackbone`` with soft-prompt attacks and ``GP.DGR``.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, Field

from ceu.backbones.base import Backbone
from ceu.methods.eap import rollout_steps, sample_until_step
from ceu.ops.params import (
    TrainParamSelector,
    clone_frozen_unet,
    configure_trainable_params,
    snapshot_parameters_cpu,
    summarize_parameter_edits,
)
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching AEGIS (``AEGIS.py``)."""

    selector: TrainParamSelector = "noxattn"
    iterations: int = Field(default=1000, ge=1)
    lr: float = Field(default=1e-5, gt=0.0)
    mu: float = Field(default=0.2, ge=0.0)
    w_init: float = Field(default=0.0, ge=0.0)
    attack_method: Literal["pgd", "fast_at"] = "fast_at"
    adv_prompt_num: int = Field(default=1, ge=1)
    attack_steps: int = Field(default=1, ge=1)
    attack_lr: float = Field(default=1e-3, gt=0.0)
    adv_prompt_update_step: int = Field(default=1, ge=1)
    warmup_iter: int = Field(default=0, ge=0)
    ddim_steps: int = Field(default=50, ge=2)
    start_guidance: float = 3.0
    negative_guidance: float = 1.0
    rollout_cfg: bool = True
    resolution: int | None = Field(default=None, ge=8)


class DynamicGradientRegularizer:
    """Gradient Projection Dynamic Regularization (``AEGIS.py::GP.DGR``)."""

    def __init__(self, orig_params: list[torch.Tensor], *, mu: float = 0.2, w_init: float = 0.0) -> None:
        self.orig_params = [p.detach().clone() for p in orig_params]
        self.mu = float(mu)
        self.w_init = float(w_init)
        self.pre_g_hat: dict[int, torch.Tensor] = {}
        self.w: dict[int, float] = {}
        self.step_count = 0

    @torch.no_grad()
    def step(self, params: list[nn.Parameter]) -> tuple[float, float]:
        """Project conflicting unlearning gradients orthogonally away from parameter drift."""
        cos_sum = 0.0
        w_sum = 0.0
        count = 0
        for idx, (param, orig) in enumerate(zip(params, self.orig_params)):
            if param.grad is None:
                continue
            g_e = param.grad.detach()
            g_r = 2.0 * (param.detach() - orig.to(device=param.device, dtype=param.dtype))
            flat_e = g_e.reshape(-1)
            flat_r = g_r.reshape(-1)
            r_norm = flat_r.norm(p=2)
            denom = (r_norm**2).clamp_min(1e-12)
            cos_sum += float(F.cosine_similarity(flat_e.unsqueeze(0), flat_r.unsqueeze(0), dim=-1).item())
            dgr_w = torch.dot(flat_e, flat_r) / denom
            g_proj = g_r * dgr_w
            flat_proj = g_proj.reshape(-1)

            prev = self.pre_g_hat.get(idx, flat_proj)
            delta_w = float(torch.sign(torch.dot(flat_e, prev)).item())
            cur_w = self.w.get(idx, self.w_init)
            new_w = max(self.w_init, min(cur_w - self.mu * delta_w, 1e6))
            self.w[idx] = new_w
            self.pre_g_hat[idx] = flat_proj.clone()
            w_sum += new_w

            if float(torch.dot(flat_e, flat_r).item()) < 0.0:
                param.grad.copy_(g_e - new_w * g_proj)
            count += 1

        self.step_count += 1
        if count == 0:
            return 0.0, 0.0
        return cos_sum / float(count), w_sum / float(count)


def _rollout(
    backbone: Backbone,
    scheduler: DDIMScheduler,
    code: torch.Tensor,
    emb_0: torch.Tensor,
    cond: torch.Tensor,
    *,
    t_enc: int,
    ddim_steps: int,
    start_guidance: float,
    rollout_cfg: bool,
) -> torch.Tensor:
    """Denoise ``code`` with the current UNet until ``t_enc`` DDIM steps remain."""
    until = rollout_steps(t_enc, ddim_steps)
    if rollout_cfg:
        return sample_until_step(
            backbone.unet, scheduler, code, emb_0, cond, until=until, ddim_steps=ddim_steps, guidance_scale=start_guidance
        )
    scheduler.set_timesteps(ddim_steps, device=backbone.device)
    z = code
    for ts in scheduler.timesteps[:until]:
        eps = backbone.unet(scheduler.scale_model_input(z, ts), ts, encoder_hidden_states=cond).sample
        z = scheduler.step(eps, ts, z).prev_sample
    return z


def _sample_training_point(
    scheduler: DDIMScheduler, ddim_steps: int, shape: tuple[int, int, int, int], backbone: Backbone, gen: torch.Generator
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Draw ``t_enc`` (0 = clean), a DDPM timestep in its bin, and the start noise."""
    n_train = int(getattr(scheduler.config, "num_train_timesteps", 1000))
    t_enc = int(torch.randint(0, ddim_steps, (1,), generator=gen, device=backbone.device).item())
    lo = round((t_enc / float(ddim_steps)) * n_train)
    hi = min(n_train, max(lo + 1, round(((t_enc + 1) / float(ddim_steps)) * n_train)))
    t_ddpm = torch.randint(lo, hi, (1,), generator=gen, device=backbone.device)
    return t_enc, t_ddpm, torch.randn(shape, generator=gen, device=backbone.device, dtype=backbone.dtype)


def insert_prefix(base: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
    """Insert ``prefix`` after BOS and shift the prompt right, keeping the sequence length."""
    return torch.cat([base[:, :1], prefix, base[:, 1 : base.shape[1] - prefix.shape[1]]], dim=1)


def aegis_soft_prompt_attack(
    backbone: Backbone,
    unet_orig: nn.Module,
    scheduler: DDIMScheduler,
    concept: str,
    emb_0: torch.Tensor,
    emb_p: torch.Tensor,
    *,
    adv_prompt_num: int,
    attack_steps: int,
    attack_lr: float,
    attack_method: Literal["pgd", "fast_at"],
    ddim_steps: int,
    start_guidance: float,
    rollout_cfg: bool,
    lat_hw: tuple[int, int],
    in_channels: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optimize the two AEGIS prefixes and return ``(attacked student prompt, adversarial erasure target)``.

    The student prefix makes the current UNet recover the concept. The target prefix (AET) is pulled towards
    the concept scores of both the frozen and the current UNet. Each starts from random vocabulary tokens.
    """
    vocab_size = len(backbone.tokenizer)
    base_tok, ids, _mask = backbone.token_embeddings([concept])
    max_prefix = max(1, base_tok.shape[1] - 2)

    def _init(n_tokens: int) -> nn.Parameter:
        n = min(n_tokens, max_prefix)
        new_ids = torch.randint(0, vocab_size, (1, n), generator=generator, device=base_tok.device)
        table = backbone.text_encoder.get_input_embeddings()
        return nn.Parameter(table(new_ids).detach().to(base_tok.dtype).clone())

    student, target = _init(1), _init(int(adv_prompt_num))
    opt = torch.optim.Adam([student, target], lr=attack_lr)

    def _encode(prefix: torch.Tensor) -> torch.Tensor:
        return backbone.encode_from_embeddings(insert_prefix(base_tok, prefix), ids).tokens

    shape = (1, in_channels, lat_hw[0], lat_hw[1])
    req_unet = [p.requires_grad for p in backbone.unet.parameters()]
    for p in backbone.unet.parameters():
        p.requires_grad_(False)
    try:
        for _ in range(attack_steps):
            t_enc, t_ddpm, code = _sample_training_point(scheduler, ddim_steps, shape, backbone, generator)
            with torch.no_grad():
                z = _rollout(
                    backbone, scheduler, code, emb_0, emb_p,
                    t_enc=t_enc, ddim_steps=ddim_steps, start_guidance=start_guidance, rollout_cfg=rollout_cfg,
                )
                e_p = unet_orig(z, t_ddpm, encoder_hidden_states=emb_p).sample
                e_cur = backbone.unet(z, t_ddpm, encoder_hidden_states=emb_p).sample

            e_student = backbone.unet(z, t_ddpm, encoder_hidden_states=_encode(student)).sample
            e_target = unet_orig(z, t_ddpm, encoder_hidden_states=_encode(target)).sample
            loss = F.mse_loss(e_student, e_p) + F.mse_loss(e_target, e_p) + F.mse_loss(e_target, e_cur)
            grads = torch.autograd.grad(loss, [student, target])
            if attack_method == "fast_at":
                with torch.no_grad():
                    for prefix, grad in zip((student, target), grads):
                        prefix.sub_(attack_lr * grad.sign())
            else:
                student.grad, target.grad = grads
                opt.step()

        with torch.no_grad():
            return _encode(student).detach(), _encode(target).detach()
    finally:
        for p, flag in zip(backbone.unet.parameters(), req_unet):
            p.requires_grad_(flag)


def _latent_hw(backbone: Backbone, resolution: int | None) -> tuple[int, int]:
    if resolution is not None:
        s = resolution // 8
        return s, s
    s = int(getattr(backbone.unet.config, "sample_size", 64))
    return s, s


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Execute AEGIS unlearning with soft-prompt adversarial defense + GP DGR regularization."""
    if not spec.erase:
        raise ValueError("AEGIS requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)
    gen = torch.Generator(device=backbone.device).manual_seed(spec.seed)

    base_snapshot_cpu = snapshot_parameters_cpu(backbone)
    unet_orig = clone_frozen_unet(backbone)
    trainable_names, trainable_params = configure_trainable_params(backbone, hp.selector)
    if not trainable_params:
        raise RuntimeError(f"AEGIS selector {hp.selector!r} matched zero UNet parameters.")

    dgr = DynamicGradientRegularizer(trainable_params, mu=hp.mu, w_init=hp.w_init)
    optimizer = torch.optim.Adam(trainable_params, lr=hp.lr)
    scheduler = DDIMScheduler.from_config(backbone.scheduler.config)
    lat_h, lat_w = _latent_hw(backbone, hp.resolution)
    in_channels = int(getattr(backbone.unet.config, "in_channels", 4))

    anchor_str = spec.anchor if isinstance(spec.anchor, str) else (spec.anchor[0] if spec.anchor else "")
    with torch.no_grad():
        emb_0 = backbone.encode([anchor_str]).tokens
        emb_map = {w: backbone.encode([w]).tokens for w in spec.erase}

    adv_emb_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    loss_history: list[float] = []
    backbone.unet.train()
    logger.info(
        "AEGIS start | concepts=%s selector=%s mu=%.2f iters=%d warmup=%d",
        spec.erase,
        hp.selector,
        hp.mu,
        hp.iterations,
        hp.warmup_iter,
    )

    for step in range(hp.iterations):
        word = spec.erase[int(torch.randint(0, len(spec.erase), (1,), generator=gen, device=backbone.device).item())]
        emb_p = emb_map[word]

        if step >= hp.warmup_iter and (step - hp.warmup_iter) % hp.adv_prompt_update_step == 0:
            adv_emb_cache[word] = aegis_soft_prompt_attack(
                backbone,
                unet_orig,
                scheduler,
                word,
                emb_0,
                emb_p,
                adv_prompt_num=hp.adv_prompt_num,
                attack_steps=hp.attack_steps,
                attack_lr=hp.attack_lr,
                attack_method=hp.attack_method,
                ddim_steps=hp.ddim_steps,
                start_guidance=hp.start_guidance,
                rollout_cfg=hp.rollout_cfg,
                lat_hw=(lat_h, lat_w),
                in_channels=in_channels,
                generator=gen,
            )

        # AEGIS attacks both sides: the student prompt and the concept that is erased (AET).
        emb_n, emb_t = adv_emb_cache.get(word, (emb_p, emb_p))
        optimizer.zero_grad(set_to_none=True)

        t_enc, t_ddpm, code = _sample_training_point(scheduler, hp.ddim_steps, (1, in_channels, lat_h, lat_w), backbone, gen)
        with torch.no_grad():
            z = _rollout(
                backbone, scheduler, code, emb_0, emb_t,
                t_enc=t_enc, ddim_steps=hp.ddim_steps, start_guidance=hp.start_guidance, rollout_cfg=hp.rollout_cfg,
            )
            e_0 = unet_orig(z, t_ddpm, encoder_hidden_states=emb_0).sample
            e_p = unet_orig(z, t_ddpm, encoder_hidden_states=emb_t).sample

        e_n = backbone.unet(z, t_ddpm, encoder_hidden_states=emb_n).sample
        target = e_0 - hp.negative_guidance * (e_p - e_0)
        loss = F.mse_loss(e_n, target)
        loss.backward()
        _cos, _w_mean = dgr.step(trainable_params)
        optimizer.step()
        loss_history.append(float(loss.detach().item()))

    backbone.unet.eval()
    edited_keys = list(trainable_names)
    edit_stats = summarize_parameter_edits(base_snapshot_cpu, backbone, edited_keys)
    wall_s = time.perf_counter() - t0

    return {
        "edited": edited_keys,
        "metrics": {
            "n_edited_tensors": len(edited_keys),
            "n_dgr_steps": dgr.step_count,
            "loss_initial": loss_history[0],
            "loss_final": loss_history[-1],
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
