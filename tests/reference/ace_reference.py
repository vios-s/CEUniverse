# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for ACE dual anti-editing & prior loss."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def reference_ace_loss(
    e_n_0: torch.Tensor,
    e_n: torch.Tensor,
    e_prior: torch.Tensor,
    e_0: torch.Tensor,
    e_p: torch.Tensor,
    e_prior_ori: torch.Tensor,
    *,
    neg_guid: float = 1.0,
    sur_scale: float = 1.0,
    null_w: float = 0.5,
    pl_w: float = 0.5,
    clip_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    surrogate = torch.zeros_like(e_0)
    for j in range(e_prior_ori.shape[0]):
        s = float(clip_scales[j].item()) if clip_scales is not None else 1.0
        surrogate = surrogate + s * (e_prior_ori[j : j + 1] - e_0)
    l_null = F.mse_loss(e_n_0, e_0 + neg_guid * (e_p - e_0) - sur_scale * surrogate)
    l_cond = F.mse_loss(e_n, e_0 - neg_guid * (e_p - e_0))
    l_erase = null_w * l_null + (1.0 - null_w) * l_cond
    l_prior = F.mse_loss(e_prior, e_prior_ori)
    return (1.0 - pl_w) * l_erase + pl_w * l_prior
