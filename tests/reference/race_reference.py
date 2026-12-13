# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for RACE PGD embedding attack + ESD Lasso loss."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def reference_race_step(
    unet_student: nn.Module,
    e_0: torch.Tensor,
    e_p: torch.Tensor,
    e_n: torch.Tensor,
    *,
    negative_guidance: float = 1.0,
    params: list[nn.Parameter] | None = None,
    orig_params: list[torch.Tensor] | None = None,
    lasso: bool = False,
    lasso_lambda: float = 0.1,
) -> torch.Tensor:
    loss = F.mse_loss(e_n, e_0 - negative_guidance * (e_p - e_0))
    if lasso and params and orig_params:
        loss = loss + lasso_lambda * sum(F.l1_loss(p, p0) for p, p0 in zip(params, orig_params))
    return loss
