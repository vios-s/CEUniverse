# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for AEGIS GP Dynamic Gradient Regularization."""
from __future__ import annotations

import torch


class ReferenceGP:
    def __init__(self, orig_params: list[torch.Tensor], mu: float = 0.2) -> None:
        self.parameter_orig = [p.detach().clone() for p in orig_params]
        self.mu = mu
        self.pre_g_hat: list[torch.Tensor] = []
        self.w: list[float] = []
        self.w_init = 0.0
        self.t = 0

    def dgr(self, params: list[torch.nn.Parameter]) -> None:
        idx = 0
        for p1, p2 in zip(params, self.parameter_orig):
            if p1.grad is None:
                continue
            g_e = p1.grad.data
            g_r = 2.0 * (p1.data - p2.data)
            grad_e = g_e.reshape(-1)
            grad_r = g_r.reshape(-1)
            r_norm_sq = (grad_r.norm(p=2) ** 2).clamp_min(1e-12)
            dgr_w = torch.dot(grad_e, grad_r) / r_norm_sq
            grad_proj = g_r * dgr_w
            grad_proj_flat = grad_proj.reshape(-1)
            if self.t != 0:
                delta_w = torch.sign(torch.dot(grad_e, self.pre_g_hat[idx])).item()
                new_w = max(self.w_init, min(self.w[idx] - self.mu * delta_w, 1e6))
                self.w[idx] = new_w
                self.pre_g_hat[idx] = grad_proj_flat.detach().clone()
            else:
                delta_w = torch.sign(torch.dot(grad_e, grad_proj_flat)).item()
                new_w = max(self.w_init, min(self.w_init - self.mu * delta_w, 1e6))
                self.w.append(new_w)
                self.pre_g_hat.append(grad_proj_flat.detach().clone())
            if float((grad_e * grad_r).sum().item()) < 0.0:
                g_step = g_e - self.w[idx] * grad_proj
                p1.grad.data.copy_(g_step)
            idx += 1
        self.t += 1
