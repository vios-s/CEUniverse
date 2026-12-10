# MIT License — Copyright (c) 2026 CEUniverse authors
"""Unit tests for shared float64 NormalEquations solver."""
from __future__ import annotations

import torch

from ceu.ops.closed_form import (
    NormalEquations,
    kmeans_euclidean,
    nullspace_projector,
    speed_solve_delta,
)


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


def test_kmeans_euclidean_determinism_and_degenerate_rows() -> None:
    torch.manual_seed(7)
    pts = torch.cat(
        [
            torch.tensor([0.0, 0.0]) + 0.01 * torch.randn(8, 2),
            torch.tensor([10.0, 10.0]) + 0.01 * torch.randn(8, 2),
            torch.tensor([-10.0, 5.0]) + 0.01 * torch.randn(8, 2),
        ],
        dim=0,
    )
    a = kmeans_euclidean(pts, num_clusters=3, seed=42)
    b = kmeans_euclidean(pts, num_clusters=3, seed=42)
    assert a.dtype == torch.float64 and a.shape == (3, 2)
    assert torch.equal(a, b)

    # Fewer unique rows than clusters (degenerate) -> no NaN, valid shape
    dup = torch.tensor([[1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [3.0, 4.0]], dtype=torch.float32)
    deg = kmeans_euclidean(dup, num_clusters=5, seed=0)
    assert deg.shape == (5, 2)
    assert bool(torch.isfinite(deg).all())


def test_nullspace_projector_and_speed_solve_delta() -> None:
    torch.manual_seed(11)
    basis = torch.randn(16, 4, dtype=torch.float64)
    cov = basis @ basis.T  # rank 4 -> 12 null directions
    P, rank = nullspace_projector(cov, threshold=1e-6)
    assert rank == 12
    assert float((P - P.T).abs().max().item()) <= 1e-12
    assert float((P @ P - P).abs().max().item()) <= 1e-11

    W = torch.randn(8, 16, dtype=torch.float64)
    c_t = torch.randn(3, 16, dtype=torch.float64)
    c_a = torch.randn(3, 16, dtype=torch.float64)
    sum_tt = c_t.T @ c_t
    sum_at = c_a.T @ c_t
    K2 = torch.randn(16, 4, dtype=torch.float64)

    delta = speed_solve_delta(W, sum_tt, sum_at, P, K2, retain_scale=0.7, lamb=0.5)
    I_d = torch.eye(16, dtype=torch.float64)
    I_k = torch.eye(4, dtype=torch.float64)
    M = torch.inverse(sum_tt @ P + 0.7 * I_d)
    explicit = W @ (sum_at - sum_tt) @ P @ (I_d - M @ K2 @ torch.inverse(K2.T @ P @ M @ K2 + 0.5 * I_k) @ K2.T @ P) @ M
    rel = float((delta - explicit).norm().item() / max(explicit.norm().item(), 1e-12))
    assert rel <= 1e-11

    zero_delta = speed_solve_delta(W, sum_tt, sum_at, torch.zeros(16, 16), K2, retain_scale=0.7, lamb=0.5)
    assert float(zero_delta.abs().max().item()) == 0.0
