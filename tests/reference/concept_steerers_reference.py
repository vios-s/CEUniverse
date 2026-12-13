# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for k-SAE forward pass and top-k steering delta."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def reference_topk_sae_forward(
    x: torch.Tensor,
    pre_bias: torch.Tensor,
    w_enc: torch.Tensor,
    latent_bias: torch.Tensor,
    w_dec: torch.Tensor,
    k_sparse: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    centered = x - pre_bias
    pre_acts = F.relu(F.linear(centered, w_enc) + latent_bias)
    vals, idx = torch.topk(pre_acts, k=min(k_sparse, pre_acts.shape[-1]), dim=-1)
    sparse = torch.zeros_like(pre_acts)
    sparse.scatter_(-1, idx, vals)
    recons = F.linear(sparse, w_dec) + pre_bias
    return recons, sparse
