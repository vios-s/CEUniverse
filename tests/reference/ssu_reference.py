# MIT License — Copyright (c) 2026 CEUniverse authors
"""Retyped from adarsh05062022/SSU-code @1b93616 (no licence stated): ``_build_mask_from_fisher`` of
SD/saliency/fisher_mask.py, the ``dual_fisher`` branch of SDXL/Experiments/nash/mask_variants_nsfw.py, and
``flatten_grads`` / ``nash_step`` / ``unpack_update_to_grads`` of SD/ssu_nsfw.py, without logging."""
from __future__ import annotations

import torch


def _z(x):
    return (x - x.mean()) / x.std().clamp(min=1e-10)


def _topk_mask(score, target_density):
    k = max(1, int(target_density * score.numel()))
    mask_flat = torch.zeros(score.numel(), dtype=torch.bool, device=score.device)
    mask_flat[torch.topk(score, k).indices] = True
    return mask_flat


def build_mask_from_fisher(accum_fisher_f, accum_fisher_r, target_density, lambda_tradeoff, importance_variant):
    global_f = torch.cat([f.reshape(-1) for f in accum_fisher_f])
    global_r = torch.cat([r.reshape(-1) for r in accum_fisher_r])
    ratio = global_f / (global_r + 1e-10)
    f_std = global_f.std().clamp(min=1e-10)
    r_std = global_r.std().clamp(min=1e-10)
    diff = (global_f / f_std) - lambda_tradeoff * (global_r / r_std)
    if importance_variant == "ratio":
        score = _z(ratio)
    elif importance_variant == "difference":
        score = _z(diff)
    else:
        score = 0.5 * _z(ratio) + 0.5 * _z(diff)
    return _topk_mask(score, target_density)


def build_mask_sdxl_dual_fisher(accum_f, accum_r, target_density, lambda_tradeoff=1.0):
    global_f = torch.cat([f.reshape(-1) for f in accum_f]).clamp(min=1e-10)
    global_r = torch.cat([r.reshape(-1) for r in accum_r]).clamp(min=1e-10)
    log_ratio = torch.log(global_f) - torch.log(global_r)
    f_std = global_f.std().clamp(min=1e-10)
    r_std = global_r.std().clamp(min=1e-10)
    diff = (global_f / f_std) - lambda_tradeoff * (global_r / r_std)
    score = 0.5 * _z(log_ratio) + 0.5 * _z(diff)
    return _topk_mask(score, target_density)


def flatten_grads(parameters, grads):
    return torch.cat([
        g.detach().reshape(-1) if g is not None else torch.zeros(p.numel(), device=p.device)
        for p, g in zip(parameters, grads)
    ])


def unpack_update_to_grads(parameters, flat_update, numel_list):
    offset = 0
    for p, n in zip(parameters, numel_list):
        chunk = flat_update[offset: offset + n].view_as(p)
        p.grad = chunk.clone() if p.grad is None else p.grad.copy_(chunk)
        offset += n


def nash_step(gr_masked, gf_masked, eps=1e-8):
    norm_gr = torch.clamp(torch.norm(gr_masked), min=1e-6)
    norm_gf = torch.clamp(torch.norm(gf_masked), min=1e-6)
    cos_phi = torch.clamp(torch.dot(gr_masked, gf_masked) / (norm_gr * norm_gf), -1.0 + eps, 1.0 - eps)
    sin_sq = torch.clamp(1.0 - cos_phi ** 2, min=0.0)
    if sin_sq < 1e-6:
        alpha_r = torch.tensor(0.5 / norm_gr.item(), device=gr_masked.device)
        alpha_f = torch.tensor(0.5 / norm_gf.item(), device=gr_masked.device)
    else:
        alpha_r = (1.0 / norm_gr) * torch.sqrt((1.0 - cos_phi) / (sin_sq + eps))
        alpha_f = (1.0 / norm_gf) * torch.sqrt(sin_sq * (1.0 - cos_phi))
    return alpha_r, alpha_f, cos_phi, alpha_r * gr_masked + alpha_f * gf_masked


def masked_nash_grads(parameters, grads_r, grads_f, mask_flat):
    """The update block of SSU_NSFW's training loop: leaves the merged update in ``p.grad``."""
    numel_list = [p.numel() for p in parameters]
    gr_flat = flatten_grads(parameters, grads_r)
    gf_flat = flatten_grads(parameters, grads_f)
    _, _, _, g_star = nash_step(gr_flat[mask_flat], gf_flat[mask_flat])
    update_full = torch.zeros_like(gr_flat)
    update_full[mask_flat] = g_star
    unpack_update_to_grads(parameters, update_full, numel_list)
