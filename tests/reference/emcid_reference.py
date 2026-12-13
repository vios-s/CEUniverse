# MIT License — Copyright (c) 2026 CEUniverse authors
"""Clean-room standalone EMCID normal-equation reference oracle."""
from __future__ import annotations

import torch


def reference_emcid_solve(
    cov: torch.Tensor,
    keys: torch.Tensor,
    residual: torch.Tensor,
    *,
    mom2_weight: float = 100.0,
    ridge: float = 1e-6,
) -> torch.Tensor:
    """Explicit matrix inverse oracle ``R @ (mom2_weight * cov + K K^T + ridge I)^(-1) K``^T."""
    c64 = cov.to(torch.float64)
    k64 = keys.to(torch.float64)
    r64 = residual.to(torch.float64)
    eye = torch.eye(c64.shape[0], dtype=torch.float64, device=c64.device)
    gram = mom2_weight * c64 + k64 @ k64.T + ridge * eye
    gram_inv = torch.linalg.inv(gram)
    adj_k = gram_inv @ k64
    return r64 @ adj_k.T
