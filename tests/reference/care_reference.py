# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for CARE parallel/orthogonal compositional guidance."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def reference_care_compositional_guidance(
    pred_conds: list[torch.Tensor],
    pred_uncond: torch.Tensor,
    scales: list[float],
    *,
    eta: float = 1.0,
) -> torch.Tensor:
    pos = torch.zeros_like(pred_uncond, dtype=torch.float64)
    neg = torch.zeros_like(pred_uncond, dtype=torch.float64)
    n_p = 0
    n_n = 0
    u_d = pred_uncond.to(torch.float64)
    for pc, s in zip(pred_conds, scales):
        pc_d = pc.to(torch.float64)
        diff = pc_d - u_d
        v1 = F.normalize(pc_d, dim=[-1, -2, -3], eps=1e-12)
        par = (diff * v1).sum(dim=[-1, -2, -3], keepdim=True) * v1
        orth = diff - par
        upd = orth + eta * par
        if s > 0:
            pos = pos + (s - 1.0) * upd
            n_p += 1
        else:
            neg = neg + (s - 1.0) * upd
            n_n += 1
    if n_p > 0:
        pos = pos / n_p
    if n_n > 0:
        neg = neg / n_n
    return (u_d + pos + neg).to(pred_uncond.dtype)
