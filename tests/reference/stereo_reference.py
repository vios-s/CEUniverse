# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for STEREO APG normalized & compositional guidance."""
from __future__ import annotations

import torch


def ref_project(v0: torch.Tensor, v1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dt = v0.dtype
    v0d, v1d = v0.double(), torch.nn.functional.normalize(v1.double(), dim=[-1, -2, -3])
    par = (v0d * v1d).sum(dim=[-1, -2, -3], keepdim=True) * v1d
    return par.to(dt), (v0d - par).to(dt)


def ref_normalized_guidance(
    pred_cond: torch.Tensor, pred_uncond: torch.Tensor, guidance_scale: float, eta: float = 1.0
) -> torch.Tensor:
    diff = pred_cond - pred_uncond
    par, orth = ref_project(diff, pred_cond)
    return pred_cond - (guidance_scale - 1.0) * (orth + eta * par)


def ref_compositional_guidance(
    pred_conds: list[torch.Tensor],
    pred_uncond: torch.Tensor,
    scales: list[float],
    eta: float = 1.0,
) -> torch.Tensor:
    pos = torch.zeros_like(pred_uncond)
    neg = torch.zeros_like(pred_uncond)
    pc = nc = 0
    for cond, s in zip(pred_conds, scales):
        par, orth = ref_project(cond - pred_uncond, cond)
        u = orth + eta * par
        if s > 0:
            pos += (s - 1.0) * u
            pc += 1
        else:
            neg += (s - 1.0) * u
            nc += 1
    if pc:
        pos /= pc
    if nc:
        neg /= nc
    return pred_uncond + pos + neg
