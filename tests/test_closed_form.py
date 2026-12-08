# MIT License — Copyright (c) 2026 CEUniverse authors
"""Unit tests for shared float64 NormalEquations solver."""
from __future__ import annotations

import torch

from ceu.ops.closed_form import NormalEquations


def test_solve_matches_explicit_inverse() -> None:
    torch.manual_seed(0)
    W = torch.randn(16, 32, dtype=torch.float64)
    ctx_e = torch.randn(10, 32, dtype=torch.float64)
    val_e = torch.randn(10, 16, dtype=torch.float64)
    ctx_p = torch.randn(20, 32, dtype=torch.float64)

    neq = NormalEquations(16, 32)
    neq.add_erase(ctx_e, val_e, scale=1.2)
    neq.add_preserve(ctx_p, W, scale=0.3)
    lamb = 0.5
    solved = neq.solve(W, lamb=lamb)

    mat1 = lamb * W + 1.2 * (val_e.T @ ctx_e) + 0.3 * ((ctx_p @ W.T).T @ ctx_p)
    mat2 = (
        lamb * torch.eye(32, dtype=torch.float64)
        + 1.2 * (ctx_e.T @ ctx_e)
        + 0.3 * (ctx_p.T @ ctx_p)
    )
    explicit = mat1 @ torch.inverse(mat2)
    rel = float((solved - explicit).norm().item() / max(explicit.norm().item(), 1e-12))
    assert rel <= 1e-10


def test_preserve_only_leaves_weights_unchanged() -> None:
    torch.manual_seed(1)
    W = torch.randn(12, 24, dtype=torch.float64)
    ctx_p = torch.randn(30, 24, dtype=torch.float64)

    neq = NormalEquations(12, 24)
    neq.add_preserve(ctx_p, W, scale=0.5)
    W_new = neq.solve(W, lamb=0.25)
    assert float((W_new - W).abs().max().item()) <= 1e-10


def test_internal_float64_precision_for_float32_inputs() -> None:
    torch.manual_seed(2)
    W32 = torch.randn(8, 16, dtype=torch.float32)
    ctx32 = torch.randn(12, 16, dtype=torch.float32)
    val32 = torch.randn(12, 8, dtype=torch.float32)

    neq = NormalEquations(8, 16)
    assert neq.mat1.dtype == torch.float64 and neq.mat2.dtype == torch.float64
    neq.add_erase(ctx32, val32, scale=1.0)
    out = neq.solve(W32, lamb=0.5)
    assert out.dtype == torch.float64
