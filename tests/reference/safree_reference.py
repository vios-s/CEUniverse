# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for SAFREE orthogonal text projection."""
from __future__ import annotations

import torch


def reference_safree_project(
    tokens: torch.Tensor,
    p_c: torch.Tensor,
    alpha: float = 0.01,
) -> tuple[torch.Tensor, bool]:
    out = tokens.clone()
    eye = torch.eye(p_c.shape[0], device=tokens.device, dtype=torch.float32)
    orth = eye - p_c.float()
    trig = False
    for b in range(tokens.shape[0]):
        seq = tokens[b, 1:].float()
        u_i, _, _ = torch.linalg.svd(seq.T, full_matrices=False)
        p_i = u_i @ u_i.T
        ratios = ((seq @ p_c.float()) ** 2).sum(dim=-1) / (seq**2).sum(dim=-1).clamp_min(1e-12)
        mask = ratios > alpha
        if mask.any():
            trig = True
            risky = seq[mask]
            norms = risky.norm(p=2, dim=-1, keepdim=True)
            dir_safe = risky @ p_i.T @ orth.T
            snorm = dir_safe.norm(p=2, dim=-1, keepdim=True)
            valid = snorm > (1e-4 * norms.clamp_min(1.0))
            rescaled = norms * (dir_safe / snorm.clamp_min(1e-12))
            seq2 = seq.clone()
            seq2[mask] = torch.where(valid, rescaled, torch.zeros_like(dir_safe))
            out[b, 1:] = seq2.to(tokens.dtype)
    return out, trig
