# MIT License — Copyright (c) 2026 CEUniverse authors
"""Loop-based reference for the official SAFREE token test, projection and step limit."""
from __future__ import annotations

import math

import torch


def reference_safree_project(
    hidden: torch.Tensor,
    masked_pooled: torch.Tensor,
    concept_vectors: torch.Tensor,
    *,
    alpha: float = 0.01,
    max_step: int = 10,
    slope: float = 2.5,
    midpoint: float = 5.333,
) -> tuple[torch.Tensor, int]:
    q_c = torch.linalg.qr(concept_vectors.double().T)[0]
    q_m = torch.linalg.qr(masked_pooled.double().T)[0]

    def off_concept(x: torch.Tensor) -> torch.Tensor:
        return x - q_c @ (q_c.T @ x)

    n = masked_pooled.shape[0]
    dist = [float(off_concept(row).norm()) for row in masked_pooled.double()]
    new = torch.stack([off_concept(q_m @ (q_m.T @ row)) for row in hidden.double()])
    out = hidden.double().clone()
    for i in range(n):
        others = [d for j, d in enumerate(dist) if j != i]
        if dist[i] >= (1 + alpha) * sum(others) / len(others):
            out[i + 1] = new[i + 1]
    cos = [float(new[i] @ hidden[i].double() / (new[i].norm() * hidden[i].double().norm())) for i in range(n + 2)]
    change = 1 - sum(cos) / len(cos)
    return out, round(max_step / (1 + math.exp(-2 * slope * (10 * change - midpoint))))
