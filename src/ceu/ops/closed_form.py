# MIT License — Copyright (c) 2026 CEUniverse authors
"""Shared float64 closed-form normal equations solver for cross-attention editing.

Implements the ridge-regularised least-squares projection update from Unified
Concept Editing (Gandikota et al., WACV 2024, arXiv:2308.14761, Eqs. 5 & 7):

    W' = (sum_E v_i^* c_i^T + sum_P (W c_j) c_j^T + lambda W)
         @ (sum_E c_i c_i^T + sum_P c_j c_j^T + lambda I)^{-1}

Accumulation and linear solving always run in float64 to avoid ill-conditioned
float32 normal-equation drift across devices.
"""
from __future__ import annotations

import torch


class NormalEquations:
    """Accumulate float64 normal equations and solve for an updated linear weight matrix."""

    def __init__(self, d_out: int, d_in: int, device: str | torch.device = "cpu") -> None:
        self.d_out = int(d_out)
        self.d_in = int(d_in)
        self.device = torch.device(device)
        self.mat1 = torch.zeros((self.d_out, self.d_in), dtype=torch.float64, device=self.device)
        self.mat2 = torch.zeros((self.d_in, self.d_in), dtype=torch.float64, device=self.device)

    def add_erase(self, ctx: torch.Tensor, values: torch.Tensor, scale: float = 1.0) -> None:
        """Accumulate erase targets: ctx [n, d_in], values [n, d_out]."""
        ctx64 = ctx.to(device=self.device, dtype=torch.float64)
        val64 = values.to(device=self.device, dtype=torch.float64)
        if ctx64.ndim != 2 or ctx64.shape[1] != self.d_in:
            raise ValueError(f"expected ctx shape [n, {self.d_in}], got {tuple(ctx64.shape)}")
        if val64.ndim != 2 or val64.shape != (ctx64.shape[0], self.d_out):
            raise ValueError(
                f"expected values shape [{ctx64.shape[0]}, {self.d_out}], got {tuple(val64.shape)}"
            )
        s = float(scale)
        self.mat1.add_(s * (val64.T @ ctx64))
        self.mat2.add_(s * (ctx64.T @ ctx64))

    def add_preserve(self, ctx: torch.Tensor, W: torch.Tensor, scale: float = 1.0) -> None:
        """Accumulate preserve terms mapping ctx [n, d_in] to W @ ctx^T."""
        ctx64 = ctx.to(device=self.device, dtype=torch.float64)
        W64 = W.to(device=self.device, dtype=torch.float64)
        if W64.shape != (self.d_out, self.d_in):
            raise ValueError(f"expected W shape ({self.d_out}, {self.d_in}), got {tuple(W64.shape)}")
        values = ctx64 @ W64.T
        self.add_erase(ctx64, values, scale=scale)

    def solve(self, W: torch.Tensor, lamb: float) -> torch.Tensor:
        """Solve (mat1 + lamb * W) @ (mat2 + lamb * I)^{-1} in float64."""
        W64 = W.to(device=self.device, dtype=torch.float64)
        if W64.shape != (self.d_out, self.d_in):
            raise ValueError(f"expected W shape ({self.d_out}, {self.d_in}), got {tuple(W64.shape)}")
        lam = float(lamb)
        rhs = self.mat1 + lam * W64
        lhs = self.mat2 + lam * torch.eye(self.d_in, dtype=torch.float64, device=self.device)
        # Solve W' @ lhs = rhs  <=>  lhs^T @ (W')^T = rhs^T
        return torch.linalg.solve(lhs.T, rhs.T).T


def kmeans_euclidean(
    x: torch.Tensor,
    num_clusters: int = 3,
    *,
    max_iter: int = 100,
    tol: float = 1e-4,
    seed: int = 0,
) -> torch.Tensor:
    """Deterministic float64 Lloyd's Euclidean k-means returning centers [num_clusters, d]."""
    if num_clusters < 1:
        raise ValueError(f"num_clusters must be >= 1, got {num_clusters}")
    x64 = x.detach().to(dtype=torch.float64)
    if x64.ndim != 2 or x64.shape[0] == 0:
        raise ValueError(f"expected non-empty 2D tensor, got {tuple(x64.shape)}")

    # Compute unique candidate rows in float64 on CPU for deterministic seed indexing.
    x_cpu = x64.cpu()
    uniq = torch.unique(x_cpu, dim=0)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    if uniq.shape[0] >= num_clusters:
        perm = torch.randperm(uniq.shape[0], generator=gen)[:num_clusters]
        centers = uniq[perm].clone().to(device=x64.device)
    else:
        perm = torch.randperm(uniq.shape[0], generator=gen)
        shuffled = uniq[perm]
        reps = (num_clusters + uniq.shape[0] - 1) // uniq.shape[0]
        centers = shuffled.repeat(reps, 1)[:num_clusters].clone().to(device=x64.device)

    for _ in range(max_iter):
        dists = torch.cdist(x64, centers, p=2)
        assign = dists.argmin(dim=1)
        min_dists = dists[torch.arange(x64.shape[0], device=x64.device), assign]
        new_centers = torch.zeros_like(centers)
        for c in range(num_clusters):
            mask = assign == c
            if bool(mask.any()):
                new_centers[c] = x64[mask].mean(dim=0)
            else:
                far_idx = int(min_dists.argmax().item())
                new_centers[c] = x64[far_idx]
                min_dists[far_idx] = -1.0
        shift = float(torch.norm(new_centers - centers).item())
        centers = new_centers
        if shift <= tol:
            break
    return centers


def nullspace_projector(cov: torch.Tensor, threshold: float) -> tuple[torch.Tensor, int]:
    """Compute symmetric float64 SVD null-space projector P = U_null @ U_null^T and its rank."""
    cov64 = cov.detach().to(dtype=torch.float64)
    if cov64.ndim != 2 or cov64.shape[0] != cov64.shape[1]:
        raise ValueError(f"expected square covariance matrix, got {tuple(cov64.shape)}")
    cov64 = 0.5 * (cov64 + cov64.T)
    u, s, _ = torch.linalg.svd(cov64, full_matrices=True)
    mask = s < float(threshold)
    u_null = u[:, mask]
    return u_null @ u_null.T, int(u_null.shape[1])


def speed_solve_delta(
    W: torch.Tensor,
    sum_tt: torch.Tensor,
    sum_at: torch.Tensor,
    P: torch.Tensor,
    K2: torch.Tensor,
    *,
    retain_scale: float,
    lamb: float,
) -> torch.Tensor:
    """Solve SPEED null-space and in-prior constrained weight update ΔW in float64."""
    dev = W.device
    W64 = W.detach().to(device=dev, dtype=torch.float64)
    tt64 = sum_tt.detach().to(device=dev, dtype=torch.float64)
    at64 = sum_at.detach().to(device=dev, dtype=torch.float64)
    P64 = P.detach().to(device=dev, dtype=torch.float64)
    K264 = K2.detach().to(device=dev, dtype=torch.float64)

    d_in = W64.shape[1]
    k = K264.shape[1]
    if float(P64.abs().max().item()) == 0.0:
        return torch.zeros_like(W64, dtype=torch.float64)

    eye_d = torch.eye(d_in, dtype=torch.float64, device=dev)
    eye_k = torch.eye(k, dtype=torch.float64, device=dev)

    lhs_m = tt64 @ P64 + float(retain_scale) * eye_d
    M = torch.linalg.solve(lhs_m, eye_d)

    inner = K264.T @ P64 @ M @ K264 + float(lamb) * eye_k
    rhs_inner = K264.T @ P64 @ M
    if float(lamb) == 0.0:
        try:
            X = torch.linalg.solve(inner, rhs_inner)
        except torch.linalg.LinAlgError:
            X = torch.linalg.lstsq(inner, rhs_inner).solution
    else:
        X = torch.linalg.solve(inner, rhs_inner)

    return W64 @ (at64 - tt64) @ P64 @ (M - M @ K264 @ X)
