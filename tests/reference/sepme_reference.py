# MIT License — Copyright (c) 2026 CEUniverse authors
"""Loss as in AdvLearnLab/SRS-ME @8596d7d: train-scripts/SRS_ME.py:147-159 (L1 sum per layer, mean over layers)."""
from __future__ import annotations

import torch


def reference_nullspace_svd(retain_tokens: torch.Tensor, *, svd_tol: float = 1e-4) -> torch.Tensor:
    """Explicit SVD nullspace oracle over retain concept embeddings."""
    mat = retain_tokens.to(torch.float64)
    _u, s, vh = torch.linalg.svd(mat, full_matrices=True)
    rank = int((s > svd_tol * s[0]).sum().item())
    if rank < mat.shape[1]:
        return vh[rank:]
    return vh[mat.shape[1] - max(1, mat.shape[1] // 4) :]


def reference_sepme_loss(
    eps_s_cond: torch.Tensor,
    eps_s_uncond: torch.Tensor,
    eps_0_cond: torch.Tensor,
    eps_0_uncond: torch.Tensor,
    delta_weights: list[torch.Tensor],
    *,
    reg_beta: float = 1e-4,
) -> torch.Tensor:
    """Direct transcription of SepME inner-product suppression + L1 regularization."""
    prod = (eps_s_cond - eps_s_uncond) * (eps_0_cond - eps_0_uncond)
    dir_loss = prod.mean()
    reg = sum(dw.abs().sum() for dw in delta_weights) / max(1, len(delta_weights))
    return dir_loss + reg_beta * reg
