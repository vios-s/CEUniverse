# MIT License — Copyright (c) 2026 CEUniverse authors
"""Clean-room standalone TICoE HVRL & CCCM reference oracle."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def reference_cccm_mix(bank: torch.Tensor, weights: torch.Tensor, noise: torch.Tensor, *, noise_std: float = 0.001) -> torch.Tensor:
    """Explicit convex mixture + Gaussian jitter + LayerNorm oracle."""
    mixed = (bank * weights.view(-1, 1, 1)).sum(dim=0, keepdim=True)
    if noise_std > 0:
        mixed = mixed + noise * noise_std
    return F.layer_norm(mixed, mixed.shape[-1:])
