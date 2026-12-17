# MIT License — Copyright (c) 2026 CEUniverse authors
"""Loop-based reference for the Semantic Surgery gate and joint-direction edit."""
from __future__ import annotations

from collections.abc import Callable

import torch


def reference_semantic_surgery_edit(
    hidden: torch.Tensor,
    d_concepts: torch.Tensor,
    joint_direction: Callable[[tuple[int, ...]], torch.Tensor],
    *,
    beta: float,
    gamma: float,
    alpha_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = hidden.clone()
    alphas = torch.zeros(hidden.shape[0], d_concepts.shape[0])
    for b, h in enumerate(hidden):
        for c, d in enumerate(d_concepts):
            cos = sum(float(h[i] @ d[i] / (h[i].norm() * d[i].norm())) for i in range(h.shape[0])) / h.shape[0]
            a = float(torch.sigmoid(torch.tensor((cos + beta) / gamma)))
            alphas[b, c] = a if a >= alpha_threshold else 0.0
        active = tuple(c for c in range(d_concepts.shape[0]) if alphas[b, c] > 0)
        if active:
            out[b] = h - alphas[b].max() * joint_direction(active)
    return out, alphas
