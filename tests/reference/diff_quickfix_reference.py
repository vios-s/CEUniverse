# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for Diff-QuickFix normal-equation solve."""
from __future__ import annotations

import torch
import torch.nn as nn


def reference_diff_quickfix_solve(
    proj: nn.Linear,
    contexts: list[torch.Tensor],
    targets: list[torch.Tensor],
    lamb: float = 0.01,
) -> torch.Tensor:
    W = proj.weight.detach().to(torch.float64)
    b = proj.bias.detach().to(torch.float64) if proj.bias is not None else None
    m1 = lamb * W.clone()
    m2 = lamb * torch.eye(W.shape[1], dtype=torch.float64, device=W.device)
    for k, v in zip(contexts, targets):
        kd = k.to(torch.float64)
        vd = v.to(torch.float64)
        if b is not None:
            vd = vd - b.unsqueeze(0)
        m1 = m1 + vd.T @ kd
        m2 = m2 + kd.T @ kd
    return m1 @ torch.linalg.inv(m2)
