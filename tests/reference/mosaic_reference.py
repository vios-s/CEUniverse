# MIT License — Copyright (c) 2026 CEUniverse authors
"""Test oracle: the mask and sampling loop of kojunseok0217/Mosaic @4050c72, mosaic_runner/run_mosaic_flux.py, retyped.

Upstream states no licence; permission from the authors is pending. Left out: plots, EMA and the options that the
README command does not use.
"""
from __future__ import annotations

import torch


def normalize_quantile(x, q_low=0.05, q_high=0.95, eps=1e-6):
    x_f = x.float()
    low = torch.quantile(x_f, q_low)
    high = torch.quantile(x_f, q_high)
    return ((x_f - low) / (high - low + eps)).clamp(0.0, 1.0).to(x.dtype)


def compose(v_base_c, v_loras, q_low=0.1, q_high=0.9, continuous_mask_threshold=0.5):
    """mask_type="continuous", scaling=True, do_ema=False"""
    K = len(v_loras)
    d = torch.stack([(v_base_c - v_k).norm(dim=-1) for v_k in v_loras], dim=0)
    m = torch.stack([normalize_quantile(d[k], q_low, q_high) for k in range(K)], dim=0)
    denom = d.sum(dim=0) + 1e-6
    r = d / denom.unsqueeze(0)
    m = r * m
    m = (m >= continuous_mask_threshold).to(m.dtype)
    m_base = (m.sum(dim=0) == 0).to(m.dtype)
    mask_base_ = m_base.unsqueeze(-1)
    mask_ = m.unsqueeze(-1)
    v_comp = mask_base_ * v_base_c
    for k, v_k in enumerate(v_loras):
        v_comp = v_comp + mask_[k] * v_k
    return v_comp


def run_mosaic(base_vf, lora_vfs, latents, scheduler, mask_apply_start_step=0, mask_apply_end_step=21):
    """Sampling loop. base_vf and lora_vfs are functions of (latents, t); scheduler timesteps are already set."""
    for step_idx, t in enumerate(scheduler.timesteps):
        do_apply = mask_apply_start_step <= step_idx <= mask_apply_end_step
        v_comp = base_vf(latents, t)
        if do_apply:
            v_comp = compose(v_comp, [f(latents, t) for f in lora_vfs])
        latents = scheduler.step(v_comp, t, latents).prev_sample
    return latents
