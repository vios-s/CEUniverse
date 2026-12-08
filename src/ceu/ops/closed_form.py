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
