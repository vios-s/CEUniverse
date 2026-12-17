# MIT License — Copyright (c) 2026 CEUniverse authors
"""EAP (Erasing Undesirable Concepts in Diffusion Models with Adversarial Preservation).

Clean-room reimplementation of EAP (Bui et al., NeurIPS 2024; upstream
``erase-eval/train_methods/train_eap.py``) onto ``SDUNetBackbone`` with
in-memory vocabulary clustering, pure-PyTorch 1D k-means, and no disk caches
or sklearn/torch_kmeans dependencies.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any, Literal

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, Field

from ceu.backbones.base import Backbone
from ceu.ops.params import (
    TrainParamSelector,
    clone_frozen_unet,
    configure_trainable_params,
    snapshot_parameters_cpu,
    summarize_parameter_edits,
)
from ceu.ops.targets import cfg_combine, negative_guidance_target
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": False,
}


class HParams(BaseModel):
    """Hyperparameters matching EAP (``train_eap.py`` & ``utils.py``)."""

    selector: TrainParamSelector = "xattn"
    iterations: int = Field(default=1000, ge=1)
    pgd_num_steps: int = Field(default=2, ge=1)
    lr: float = Field(default=1e-5, gt=0.0)
    gumbel_lr: float = Field(default=1e-3, gt=0.0)
    gumbel_temp: float = Field(default=2.0, gt=0.0)
    gumbel_hard: int = Field(default=0, ge=0, le=1)
    gumbel_k_closest: int = Field(default=1000, ge=1)
    gumbel_num_centers: int = Field(default=100, ge=0)
    sim_metric: Literal["l2", "cosine"] = "l2"
    ignore_special_tokens: bool = True
    max_vocab_scan: int = Field(default=5000, ge=16)
    ddim_steps: int = Field(default=50, ge=2)
    start_guidance: float = 3.0
    negative_guidance: float = 1.0
    preserve_weight: float = Field(default=1.0, ge=0.0)
    resolution: int | None = Field(default=None, ge=8)
    alpha_bar_source: Literal["ddpm", "ddim_idx"] = "ddpm"


def _is_clean_alpha_token(token: str) -> bool:
    cleaned = token.lower().replace("</w>", "").strip()
    if not cleaned:
        return False
    return all(ch in "abcdefghijklmnopqrstuvwxyz " for ch in cleaned)


def build_candidate_pool(
    backbone: Backbone,
    *,
    preserve: list[str],
    ignore_special_tokens: bool = True,
    max_vocab_scan: int = 5000,
) -> list[str]:
    """Build deduplicated candidate tokens/phrases for adversarial preserve clustering."""
    if preserve:
        out: list[str] = []
        seen: set[str] = set()
        for item in preserve:
            if item not in seen:
                seen.add(item)
                out.append(item)
        return out

    vocab = backbone.tokenizer.get_vocab()
    candidates: list[str] = []
    for tok, _idx in sorted(vocab.items(), key=lambda kv: kv[1]):
        if ignore_special_tokens and not _is_clean_alpha_token(tok):
            continue
        cleaned = tok.replace("</w>", "").strip()
        if cleaned and cleaned not in candidates:
            candidates.append(cleaned)
        if len(candidates) >= max_vocab_scan:
            break
    if not candidates:
        # Fallback for toy synthetic tokenizers with punctuation/digit tokens
        candidates = [tok for tok, _idx in sorted(vocab.items(), key=lambda kv: kv[1])[:max_vocab_scan]]
    return candidates


def lloyd_kmeans_1d(
    values: torch.Tensor,
    num_centers: int,
    *,
    max_iter: int = 50,
) -> torch.Tensor:
    """Deterministic 1D Lloyd k-means returning sorted cluster centers."""
    n = values.numel()
    k = min(num_centers, n)
    sorted_vals, _ = torch.sort(values.to(torch.float32))
    if k <= 0 or k == n:
        return sorted_vals
    q_idx = torch.linspace(0, n - 1, steps=k, device=values.device).round().long()
    centers = sorted_vals[q_idx].clone()
    for _ in range(max_iter):
        dists = torch.abs(sorted_vals.unsqueeze(1) - centers.unsqueeze(0))
        assign = torch.argmin(dists, dim=1)
        new_centers = centers.clone()
        for ci in range(k):
            mask = assign == ci
            if mask.any():
                new_centers[ci] = sorted_vals[mask].mean()
        if torch.allclose(new_centers, centers, atol=1e-6):
            centers = new_centers
            break
        centers = new_centers
    return centers


@torch.no_grad()
def select_eap_preserve_set(
    backbone: Backbone,
    concept: str,
    candidate_pool: list[str],
    *,
    k_closest: int,
    num_centers: int,
    sim_metric: Literal["l2", "cosine"] = "l2",
) -> tuple[list[str], torch.Tensor]:
    """Select clustered closest candidate tokens and encode them into a flat matrix ``[M, seq*dim]``."""
    concept_emb = backbone.encode([concept]).tokens.reshape(1, -1)
    # Encode candidates in chunks for memory efficiency
    cand_embs_list: list[torch.Tensor] = []
    chunk = 64
    for start in range(0, len(candidate_pool), chunk):
        batch_words = candidate_pool[start : start + chunk]
        cand_embs_list.append(backbone.encode(batch_words).tokens)
    cand_embs = torch.cat(cand_embs_list, dim=0)
    cand_flat = cand_embs.reshape(len(candidate_pool), -1)

    if sim_metric == "cosine":
        sims = F.cosine_similarity(concept_emb.expand_as(cand_flat), cand_flat, dim=-1)
    else:
        sims = -torch.norm(cand_flat - concept_emb, p=2, dim=-1)

    k = min(k_closest, len(candidate_pool))
    top_vals, top_idx = torch.topk(sims, k=k, largest=True)

    if num_centers <= 0 or num_centers >= k:
        chosen_indices = top_idx.tolist()
    else:
        centers = lloyd_kmeans_1d(top_vals, num_centers)
        chosen_indices = []
        used: set[int] = set()
        for c in centers:
            diffs = torch.abs(top_vals - c)
            for idx_pos in torch.argsort(diffs).tolist():
                cand_i = int(top_idx[idx_pos].item())
                if cand_i not in used:
                    used.add(cand_i)
                    chosen_indices.append(cand_i)
                    break

    chosen_words = [candidate_pool[i] for i in chosen_indices]
    preserved_matrix = cand_embs[chosen_indices].reshape(len(chosen_indices), -1).detach()
    return chosen_words, preserved_matrix


def gumbel_softmax_sample(
    logits: torch.Tensor,
    *,
    temperature: float,
    hard: bool = False,
    generator: torch.Generator | None = None,
    eps: float = 1e-10,
) -> torch.Tensor:
    """Differentiable Gumbel-Softmax matching upstream ``train_eap.py``."""
    u = torch.rand(logits.shape, generator=generator, device=logits.device, dtype=logits.dtype)
    gumbel = -torch.log(-torch.log(u + eps) + eps)
    y = F.softmax((logits + gumbel) / float(temperature), dim=-1)
    if hard:
        y_hard = torch.zeros_like(y)
        y_hard.scatter_(-1, torch.argmax(y, dim=-1, keepdim=True), 1.0)
        y = (y_hard - y).detach() + y
    return y


def project_x0_from_eps(z_t: torch.Tensor, eps: torch.Tensor, alpha_bar: torch.Tensor | float) -> torch.Tensor:
    """Tweedie / DDIM ``x_0`` projection ``(z_t - sqrt(1 - alpha_bar) * eps) / sqrt(alpha_bar)``."""
    ab = torch.as_tensor(alpha_bar, device=z_t.device, dtype=z_t.dtype).clamp_min(1e-8)
    return (z_t - torch.sqrt(1.0 - ab) * eps) / torch.sqrt(ab)


def rollout_steps(t_enc: int, ddim_steps: int) -> int:
    """Number of DDIM steps to run so that ``t_enc`` steps remain.

    ``t_enc`` indexes ascending noise levels, so the latent must be nearly clean for a small ``t_enc``.
    The count matches the ``till_T`` stop rule of the original ESD/EAP sampler.
    """
    return min(ddim_steps, ddim_steps - t_enc + 1)


@torch.no_grad()
def sample_until_step(
    unet: torch.nn.Module,
    scheduler: DDIMScheduler,
    start_code: torch.Tensor,
    uncond_emb: torch.Tensor,
    cond_emb: torch.Tensor,
    *,
    until: int,
    ddim_steps: int,
    guidance_scale: float,
) -> torch.Tensor:
    """Roll out DDIM from noise for ``until`` steps under CFG."""
    scheduler.set_timesteps(ddim_steps, device=start_code.device)
    z = start_code
    enc = torch.cat([uncond_emb, cond_emb], dim=0)
    for step_idx in range(min(until, len(scheduler.timesteps))):
        t = scheduler.timesteps[step_idx]
        latent_in = scheduler.scale_model_input(torch.cat([z, z], dim=0), t)
        pred = unet(latent_in, t, encoder_hidden_states=enc).sample
        eps_u, eps_c = pred.chunk(2, dim=0)
        eps = cfg_combine(eps_u, eps_c, guidance_scale)
        z = scheduler.step(eps, t, z).prev_sample
    return z


def compute_eap_losses(
    *,
    z_n_student: torch.Tensor,
    z_r_student: torch.Tensor,
    z_0_orig: torch.Tensor,
    z_n_orig: torch.Tensor,
    z_r_orig: torch.Tensor,
    negative_guidance: float,
    preserve_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute EAP erasure loss and adversarial preservation loss in predicted-``x_0`` space."""
    target_neg = negative_guidance_target(z_0_orig, z_n_orig, negative_guidance)
    erase_loss = F.mse_loss(z_n_student, target_neg)
    preserve_loss = F.mse_loss(z_r_student, z_r_orig)
    total_unet_loss = erase_loss + float(preserve_weight) * preserve_loss
    return total_unet_loss, erase_loss, preserve_loss


def _latent_hw(backbone: Backbone, resolution: int | None) -> tuple[int, int]:
    if resolution is not None:
        s = resolution // 8
        return s, s
    s = int(getattr(backbone.unet.config, "sample_size", 64))
    return s, s


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Execute EAP alternating UNet unlearning + Gumbel adversarial preservation."""
    if not spec.erase:
        raise ValueError("EAP requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)
    gen = torch.Generator(device=backbone.device).manual_seed(spec.seed)

    base_snapshot_cpu = snapshot_parameters_cpu(backbone)
    unet_orig = clone_frozen_unet(backbone)
    trainable_names, trainable_params = configure_trainable_params(backbone, hp.selector)
    if not trainable_params:
        raise RuntimeError(f"EAP selector {hp.selector!r} matched zero UNet parameters.")

    optimizer_unet = torch.optim.Adam(trainable_params, lr=hp.lr)
    scheduler = DDIMScheduler.from_config(backbone.scheduler.config)

    candidate_pool = build_candidate_pool(
        backbone,
        preserve=spec.preserve,
        ignore_special_tokens=hp.ignore_special_tokens,
        max_vocab_scan=hp.max_vocab_scan,
    )

    with torch.no_grad():
        emb_0 = backbone.encode([""]).tokens
        emb_erase = {w: backbone.encode([w]).tokens for w in spec.erase}

    one_hot_dict: dict[str, torch.Tensor] = {}
    preserved_matrix_dict: dict[str, torch.Tensor] = {}
    preserved_words_dict: dict[str, list[str]] = {}
    for w in spec.erase:
        words_w, pmat_w = select_eap_preserve_set(
            backbone,
            w,
            candidate_pool,
            k_closest=hp.gumbel_k_closest,
            num_centers=hp.gumbel_num_centers,
            sim_metric=hp.sim_metric,
        )
        preserved_words_dict[w] = words_w
        preserved_matrix_dict[w] = pmat_w.to(backbone.device)
        logits_w = torch.full(
            (1, len(words_w)),
            1.0 / float(max(1, len(words_w))),
            device=backbone.device,
            dtype=emb_0.dtype,
            requires_grad=True,
        )
        one_hot_dict[w] = logits_w

    optimizer_logits = torch.optim.Adam(list(one_hot_dict.values()), lr=hp.gumbel_lr)

    lat_h, lat_w = _latent_hw(backbone, hp.resolution)
    in_channels = int(getattr(backbone.unet.config, "in_channels", 4))
    num_train_steps = int(getattr(scheduler.config, "num_train_timesteps", 1000))
    total_loop_steps = hp.pgd_num_steps * hp.iterations
    emb_shape = emb_0.shape  # (1, seq_len, hidden)

    unet_losses: list[float] = []
    adv_losses: list[float] = []

    logger.info(
        "EAP start | concepts=%s selector=%s preserve_pool=%d loop_steps=%d",
        spec.erase,
        hp.selector,
        len(candidate_pool),
        total_loop_steps,
    )

    backbone.unet.train()
    for step in range(total_loop_steps):
        word = spec.erase[int(torch.randint(0, len(spec.erase), (1,), generator=gen, device=backbone.device).item())]
        emb_n = emb_erase[word]

        optimizer_unet.zero_grad(set_to_none=True)
        optimizer_logits.zero_grad(set_to_none=True)

        weights = gumbel_softmax_sample(
            one_hot_dict[word],
            temperature=hp.gumbel_temp,
            hard=bool(hp.gumbel_hard),
            generator=gen,
        )
        emb_r = torch.matmul(weights, preserved_matrix_dict[word]).reshape(emb_shape)

        t_enc = int(torch.randint(0, hp.ddim_steps, (1,), generator=gen, device=backbone.device).item())
        og_low = round((t_enc / float(hp.ddim_steps)) * num_train_steps)
        og_high = max(og_low + 1, round(((t_enc + 1) / float(hp.ddim_steps)) * num_train_steps))
        og_high = min(og_high, num_train_steps)
        t_ddpm = torch.randint(og_low, og_high, (1,), generator=gen, device=backbone.device)

        start_code = torch.randn((1, in_channels, lat_h, lat_w), generator=gen, device=backbone.device, dtype=backbone.dtype)
        with torch.no_grad():
            z = sample_until_step(
                backbone.unet,
                scheduler,
                start_code,
                emb_0,
                emb_n,
                until=rollout_steps(t_enc, hp.ddim_steps),
                ddim_steps=hp.ddim_steps,
                guidance_scale=hp.start_guidance,
            )
            z_r = sample_until_step(
                backbone.unet,
                scheduler,
                start_code,
                emb_0,
                emb_r,
                until=rollout_steps(t_enc, hp.ddim_steps),
                ddim_steps=hp.ddim_steps,
                guidance_scale=hp.start_guidance,
            )
            e_0_org = unet_orig(z, t_ddpm, encoder_hidden_states=emb_0).sample
            e_n_org = unet_orig(z, t_ddpm, encoder_hidden_states=emb_n).sample
            e_r_org = unet_orig(z_r, t_ddpm, encoder_hidden_states=emb_r).sample

        e_n_stu = backbone.unet(z, t_ddpm, encoder_hidden_states=emb_n).sample
        e_r_stu = backbone.unet(z_r, t_ddpm, encoder_hidden_states=emb_r).sample

        if hp.alpha_bar_source == "ddim_idx":
            ab_idx = int(scheduler.timesteps[hp.ddim_steps - 1 - t_enc])
        else:
            ab_idx = min(int(t_ddpm.item()), len(scheduler.alphas_cumprod) - 1)
        alpha_bar = scheduler.alphas_cumprod[ab_idx]

        z_n_stu_x0 = project_x0_from_eps(z, e_n_stu, alpha_bar)
        z_r_stu_x0 = project_x0_from_eps(z_r, e_r_stu, alpha_bar)
        z_n_org_x0 = project_x0_from_eps(z, e_n_org, alpha_bar)
        z_0_org_x0 = project_x0_from_eps(z, e_0_org, alpha_bar)
        z_r_org_x0 = project_x0_from_eps(z_r, e_r_org, alpha_bar)

        total_unet_loss, _erase_l, preserve_l = compute_eap_losses(
            z_n_student=z_n_stu_x0,
            z_r_student=z_r_stu_x0,
            z_0_orig=z_0_org_x0,
            z_n_orig=z_n_org_x0,
            z_r_orig=z_r_org_x0,
            negative_guidance=hp.negative_guidance,
            preserve_weight=hp.preserve_weight,
        )

        if step % hp.pgd_num_steps == 0:
            total_unet_loss.backward()
            optimizer_unet.step()
            unet_losses.append(float(total_unet_loss.detach().item()))
        else:
            adv_loss = -preserve_l
            adv_loss.backward()
            optimizer_logits.step()
            adv_losses.append(float((-adv_loss).detach().item()))

    backbone.unet.eval()
    edited_keys = list(trainable_names)
    edit_stats = summarize_parameter_edits(base_snapshot_cpu, backbone, edited_keys)
    wall_s = time.perf_counter() - t0

    return {
        "edited": edited_keys,
        "metrics": {
            "n_edited_tensors": len(edited_keys),
            "n_preserve_centers": int(sum(len(v) for v in preserved_words_dict.values())),
            "unet_loss_initial": unet_losses[0] if unet_losses else 0.0,
            "unet_loss_final": unet_losses[-1] if unet_losses else 0.0,
            "adv_preserve_mse_final": adv_losses[-1] if adv_losses else 0.0,
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
